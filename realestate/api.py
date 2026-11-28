"""FastAPI service for the real-estate price predictor.

Run locally with::

    uvicorn realestate.api:app --reload

The app serves two things from one process:

* the JSON API under ``/api`` (plus unprefixed aliases, so the same app works
  behind a Vercel rewrite that hands the function the original path);
* the static single-page app in ``public/`` at ``/``.
"""

from __future__ import annotations

import contextlib
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from .config import (
    MAX_ROOMS,
    MAX_TOTAL_SQFT,
    MIN_ROOMS,
    MIN_TOTAL_SQFT,
    WEB_DIR,
)
from .inference import Predictor, UnknownLocationError, get_predictor

ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.environ.get(
        "ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if origin.strip()
]


# ----------------------------------------------------------------------
# Schemas
# ----------------------------------------------------------------------
class PropertyInput(BaseModel):
    """A home configuration to price."""

    model_config = ConfigDict(extra="forbid")

    location: str = Field(
        ..., min_length=1, max_length=120, description="Locality name"
    )
    total_sqft: float = Field(
        ...,
        ge=MIN_TOTAL_SQFT,
        le=MAX_TOTAL_SQFT,
        description="Built-up area in square feet",
    )
    bhk: int = Field(..., ge=MIN_ROOMS, le=MAX_ROOMS, description="Bedrooms")
    bath: int = Field(..., ge=MIN_ROOMS, le=MAX_ROOMS, description="Bathrooms")
    balcony: int | None = Field(
        None, ge=0, le=10, description="Balconies; inferred from the data if omitted"
    )
    ready_to_move: bool | None = Field(
        None, description="Whether the home is ready to move in"
    )


class CompareInput(PropertyInput):
    """Same as :class:`PropertyInput`, priced across many localities."""

    limit: int = Field(12, ge=1, le=30, description="How many localities to compare")


class PredictionResponse(BaseModel):
    """The estimate for one property."""

    location: str
    total_sqft: float
    bhk: int
    bath: int
    balcony: int
    ready_to_move: bool
    estimated_price_lakh: float
    price_range_lakh: list[float]
    formatted_price: str
    formatted_range: str
    price_per_sqft: float
    confidence: str
    model: str
    training_samples: int


class CompareItem(BaseModel):
    location: str
    estimated_price_lakh: float
    formatted_price: str
    price_per_sqft: float
    training_samples: int
    is_selected: bool


class CompareResponse(BaseModel):
    items: list[CompareItem]
    model: str


class LocationOut(BaseModel):
    name: str
    count: int


class LocationsResponse(BaseModel):
    locations: list[str]
    details: list[LocationOut]
    count: int


class HealthResponse(BaseModel):
    status: str
    model: str
    model_class: str
    version: str
    trained_at: str
    r2: float


class ErrorResponse(BaseModel):
    detail: str
    suggestions: list[str] = Field(default_factory=list)


# ----------------------------------------------------------------------
# Application
# ----------------------------------------------------------------------
def _predictor() -> Predictor:
    """Return the cached predictor, raising a clear error if it is missing."""
    try:
        return get_predictor()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "Model artifact is not available. Run `python -m realestate.train` "
                "to build it."
            ),
        ) from exc


def _unknown_location(exc: UnknownLocationError) -> HTTPException:
    """Build the 404 for a locality the model has never seen.

    The old Flask server caught the lookup failure and carried on with an
    all-zero one-hot row, returning a confident-looking number for a place it
    knew nothing about. A 404 with the closest known localities is the honest
    answer.
    """
    detail = (
        f"Unknown location '{exc.location}'. It is not in the training data, "
        "so no honest estimate can be given."
    )
    if exc.suggestions:
        detail += f" Did you mean: {', '.join(exc.suggestions)}?"
    return HTTPException(
        status_code=404,
        detail=detail,
        headers={"X-Suggested-Locations": ", ".join(exc.suggestions)},
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm the model cache at startup so the first request is fast."""
    # A missing artifact is reported by the health endpoint rather than
    # crashing the whole application at import time.
    with contextlib.suppress(FileNotFoundError):
        get_predictor()
    yield


def create_app(serve_static: bool = False) -> FastAPI:
    """Build the FastAPI application.

    ``serve_static`` mounts the ``public/`` SPA at ``/``. It is enabled by default
    for local and Docker runs; on Vercel the static assets are promoted to the
    CDN instead.
    """
    app = FastAPI(
        title="Real-Estate Price Prediction API",
        description=(
            "Estimates the market price of a home in Bengaluru from the "
            "configuration of the property, using a scikit-learn model trained "
            "on 13,000+ listings."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS or ["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------
    def health() -> dict:
        predictor = _predictor()
        metadata = predictor.metadata
        metrics = metadata.get("metrics", {})
        return {
            "status": "ok",
            "model": metadata.get("model_name", "unknown"),
            "model_class": metadata.get("model_class", "unknown"),
            "version": __version__,
            "trained_at": metadata.get("trained_at", "unknown"),
            "r2": float(metrics.get("r2", 0.0)),
        }

    def locations() -> dict:
        predictor = _predictor()
        counts = {
            stat["location"]: stat.get("count", 0)
            for stat in predictor.metadata.get("location_stats", [])
        }
        details = [
            {"name": name, "count": int(counts.get(name, 0))}
            for name in predictor.locations
        ]
        return {
            "locations": predictor.locations,
            "details": details,
            "count": len(predictor.locations),
        }

    def predict(payload: PropertyInput) -> dict:
        predictor = _predictor()
        try:
            return predictor.predict(
                location=payload.location,
                total_sqft=payload.total_sqft,
                bhk=payload.bhk,
                bath=payload.bath,
                balcony=payload.balcony,
                ready_to_move=(
                    True if payload.ready_to_move is None else payload.ready_to_move
                ),
            )
        except UnknownLocationError as exc:
            raise _unknown_location(exc) from exc

    def compare(payload: CompareInput) -> dict:
        predictor = _predictor()
        try:
            items = predictor.compare(
                location=payload.location,
                total_sqft=payload.total_sqft,
                bhk=payload.bhk,
                bath=payload.bath,
                balcony=payload.balcony,
                ready_to_move=(
                    True if payload.ready_to_move is None else payload.ready_to_move
                ),
                limit=payload.limit,
            )
        except UnknownLocationError as exc:
            raise _unknown_location(exc) from exc
        return {
            "items": items,
            "model": predictor.metadata.get("model_name", "unknown"),
        }

    def metrics() -> dict:
        predictor = _predictor()
        metadata = predictor.metadata
        return {
            "model": metadata.get("model_name"),
            "model_class": metadata.get("model_class"),
            "trained_at": metadata.get("trained_at"),
            "metrics": metadata.get("metrics", {}),
            "baseline": metadata.get("baseline", {}),
            "improvement": metadata.get("improvement", {}),
            "best_params": metadata.get("best_params", {}),
            "benchmark": metadata.get("benchmark", []),
            "feature_importances": metadata.get("feature_importances", []),
            "grouped_importances": metadata.get("grouped_importances", []),
            "stability": metadata.get("stability", {}),
            "location_stats": metadata.get("location_stats", []),
            "dataset": metadata.get("dataset", {}),
            "versions": metadata.get("versions", {}),
        }

    # ------------------------------------------------------------------
    # Routes: each one is registered with the /api prefix *and* an
    # unprefixed alias, so a Vercel rewrite that forwards the original
    # path still lands on the right handler.
    # ------------------------------------------------------------------
    for path, handler, methods, response_model, summary in (
        ("/health", health, ["GET"], HealthResponse, "Service and model status"),
        ("/locations", locations, ["GET"], LocationsResponse, "Known localities"),
        ("/predict", predict, ["POST"], PredictionResponse, "Estimate a price"),
        ("/compare", compare, ["POST"], CompareResponse, "Compare localities"),
        ("/metrics", metrics, ["GET"], dict, "Model metrics and benchmark"),
    ):
        app.add_api_route(
            f"/api{path}",
            handler,
            methods=methods,
            response_model=response_model,
            summary=summary,
            tags=["api"],
        )
        app.add_api_route(
            path,
            handler,
            methods=methods,
            response_model=response_model,
            summary=summary,
            tags=["api"],
            include_in_schema=False,
        )

    # ------------------------------------------------------------------
    # Static SPA -- mounted last so it never shadows an API route.
    # FastAPI registers /docs and /openapi.json when the app is
    # constructed, so they are matched before this mount.
    #
    # On Vercel this is switched off: the platform serves the root-level
    # `public/` directory from its CDN by itself, and Vercel's docs are
    # explicit that the application must not mount that directory.
    # ------------------------------------------------------------------
    if serve_static and WEB_DIR.exists():
        if hasattr(app, "frontend"):
            # The path must be absolute: FastAPI resolves a relative
            # directory against the current working directory, which is
            # not the project root on every launcher.
            app.frontend("/", directory=str(WEB_DIR))
        else:
            app.mount(
                "/", StaticFiles(directory=str(WEB_DIR), html=True), name="web"
            )
    else:

        @app.get("/", include_in_schema=False)
        def index() -> dict:
            return {
                "name": "Real-Estate Price Prediction API",
                "version": __version__,
                "docs": "/docs",
                "health": "/api/health",
            }

    return app


def _serve_static_by_default() -> bool:
    """Serve the interface from the app unless the platform already does.

    Vercel sets ``VERCEL=1`` in every function, and it serves ``public/``
    from the CDN on its own.
    """
    if "VERCEL" in os.environ:
        return False
    return os.environ.get("SERVE_STATIC", "1") == "1"


app = create_app(serve_static=_serve_static_by_default())
