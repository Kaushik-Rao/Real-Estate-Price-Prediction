"""Model loading and prediction.

``Predictor`` owns the trained artifact and answers questions about it. It is
loaded once per process (the API caches it on ``app.state``) so that a request
never pays for deserialising the model.
"""

from __future__ import annotations

import difflib
import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from .config import (
    ARTIFACTS_DIR,
    DEFAULT_BALCONY,
    DEFAULT_READY_TO_MOVE,
    METADATA_FILE,
    MODEL_FILE,
)
from .features import FEATURE_COLUMNS


def format_inr(lakh: float) -> str:
    """Format a price in INR lakh as a human-readable string.

    142.5 lakh becomes "₹1.42 Cr"; 85 lakh stays "₹85.00 Lakh".
    """
    if lakh is None:
        return "—"
    if lakh >= 100:
        return f"₹{lakh / 100:.2f} Cr"
    return f"₹{lakh:.2f} Lakh"


class UnknownLocationError(LookupError):
    """Raised when a location is not present in the training data."""

    def __init__(self, location: str, suggestions: list[str]):
        super().__init__(f"Unknown location: {location}")
        self.location = location
        self.suggestions = suggestions


class Predictor:
    """Loads the trained model and answers prediction requests."""

    def __init__(self, artifacts_dir: str | Path | None = None):
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir else ARTIFACTS_DIR
        model_path = self.artifacts_dir / MODEL_FILE.name
        metadata_path = self.artifacts_dir / METADATA_FILE.name

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {model_path}. "
                "Run `python -m realestate.train` to build it."
            )

        self.model = joblib.load(model_path)
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.locations: list[str] = list(self.metadata.get("locations", []))
        self._location_lookup = {
            self._normalise(location): location for location in self.locations
        }
        self._location_counts = {
            stat["location"]: stat.get("count", 0)
            for stat in self.metadata.get("location_stats", [])
        }
        self.defaults = self.metadata.get(
            "defaults",
            {"balcony": DEFAULT_BALCONY, "ready_to_move": DEFAULT_READY_TO_MOVE},
        )

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _normalise(location: str) -> str:
        return " ".join(str(location).strip().lower().split())

    def resolve_location(self, location: str) -> str:
        """Map a user-supplied location to its canonical spelling.

        Raises :class:`UnknownLocationError` with close alternatives when the
        locality is not in the training data. The original project silently
        treated an unknown locality as "nowhere in particular" and returned a
        confident-looking price anyway.
        """
        key = self._normalise(location)
        if key in self._location_lookup:
            return self._location_lookup[key]

        suggestions = difflib.get_close_matches(
            key, list(self._location_lookup.keys()), n=5, cutoff=0.6
        )
        raise UnknownLocationError(
            location, [self._location_lookup[match] for match in suggestions]
        )

    def _build_frame(
        self,
        location: str,
        total_sqft: float,
        bhk: int,
        bath: int,
        balcony: int | None,
        ready_to_move: bool,
    ) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "total_sqft": float(total_sqft),
                    "bath": int(bath),
                    "bhk": int(bhk),
                    "balcony": float(
                        self.defaults.get("balcony", DEFAULT_BALCONY)
                        if balcony is None
                        else balcony
                    ),
                    "sqft_per_bhk": float(total_sqft) / float(bhk),
                    "location": location,
                    "ready_to_move": int(
                        self.defaults.get("ready_to_move", DEFAULT_READY_TO_MOVE)
                        if ready_to_move is None
                        else int(ready_to_move)
                    ),
                }
            ],
            columns=FEATURE_COLUMNS,
        )

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def predict(
        self,
        location: str,
        total_sqft: float,
        bhk: int,
        bath: int,
        balcony: int | None = None,
        ready_to_move: bool = True,
    ) -> dict:
        """Estimate the price of a home, with a confidence band."""
        canonical = self.resolve_location(location)
        frame = self._build_frame(
            canonical, total_sqft, bhk, bath, balcony, ready_to_move
        )
        prediction = float(self.model.predict(frame)[0])
        prediction = max(prediction, 0.0)

        quantiles = self.metadata.get("residual_quantiles", {})
        low = prediction + float(quantiles.get("p05", 0.0))
        high = prediction + float(quantiles.get("p95", 0.0))
        low = max(low, 0.0)
        high = max(high, low)

        metrics = self.metadata.get("metrics", {})
        return {
            "location": canonical,
            "total_sqft": float(total_sqft),
            "bhk": int(bhk),
            "bath": int(bath),
            "balcony": int(frame.iloc[0]["balcony"]),
            "ready_to_move": bool(frame.iloc[0]["ready_to_move"]),
            "estimated_price_lakh": round(prediction, 2),
            "price_range_lakh": [round(low, 2), round(high, 2)],
            "formatted_price": format_inr(prediction),
            "formatted_range": f"{format_inr(low)} – {format_inr(high)}",
            "price_per_sqft": round(prediction * 100_000 / float(total_sqft), 2),
            "confidence": metrics.get("confidence", "medium"),
            "model": self.metadata.get("model_name", "unknown"),
            "training_samples": int(self._location_counts.get(canonical, 0)),
        }

    def compare(
        self,
        location: str,
        total_sqft: float,
        bhk: int,
        bath: int,
        balcony: int | None = None,
        ready_to_move: bool = True,
        limit: int = 12,
    ) -> list[dict]:
        """Price the same configuration across the most expensive localities."""
        canonical = self.resolve_location(location)
        stats = self.metadata.get("location_stats", [])
        ranked = [
            stat
            for stat in sorted(
                stats, key=lambda item: item["median_price_per_sqft"], reverse=True
            )
            if stat["location"] != "other"
        ]

        selected = {stat["location"] for stat in ranked[:limit]}
        selected.add(canonical)
        chosen = [stat for stat in ranked if stat["location"] in selected]

        results = []
        for stat in chosen:
            estimate = self.predict(
                stat["location"], total_sqft, bhk, bath, balcony, ready_to_move
            )
            results.append(
                {
                    "location": stat["location"],
                    "estimated_price_lakh": estimate["estimated_price_lakh"],
                    "formatted_price": estimate["formatted_price"],
                    "price_per_sqft": estimate["price_per_sqft"],
                    "training_samples": stat.get("count", 0),
                    "is_selected": stat["location"] == canonical,
                }
            )
        results.sort(key=lambda item: item["estimated_price_lakh"], reverse=True)
        return results

    def metrics(self) -> dict:
        """The benchmark table and everything the UI needs to draw charts."""
        return self.metadata


@lru_cache(maxsize=4)
def get_predictor(artifacts_dir: str | None = None) -> Predictor:
    """Return a cached :class:`Predictor` for the given artifacts directory."""
    return Predictor(artifacts_dir)


def clear_predictor_cache() -> None:
    """Drop cached predictors (used by the tests)."""
    get_predictor.cache_clear()


__all__ = [
    "Predictor",
    "UnknownLocationError",
    "clear_predictor_cache",
    "format_inr",
    "get_predictor",
]
