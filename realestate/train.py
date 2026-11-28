"""Training pipeline and model benchmark.

Run with::

    python -m realestate.train

The script cleans the raw dataset, benchmarks a set of candidate regressors,
picks the winner on cross-validated R², and writes three artifacts:

``artifacts/model.joblib``
    The fitted pipeline -- preprocessing and estimator in one object.
``artifacts/metrics.json``
    The full benchmark table, so the README and the UI can show real numbers.
``artifacts/metadata.json``
    Everything the API needs at inference time: locations, metrics, feature
    importances, per-locality statistics and residual quantiles.

The model that is written to disk is the one that was measured on the holdout
set. Nothing is refitted on the full dataset afterwards, so the published
metrics describe exactly the artifact that serves predictions.

Two design points are worth knowing about:

*Model selection never touches the holdout.* The winner is chosen on mean
cross-validated R²; the holdout set is scored once, at the end.

*The baseline is the original project's recipe.* ``baseline_linear`` rebuilds
the notebook's feature set (area, bathrooms, bedrooms, one-hot locality) and
its LinearRegression, so the reported improvement is measured against the
published 0.8407 rather than against a strawman.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, ShuffleSplit, train_test_split

from .cleaning import clean_dataset, load_raw_dataset, location_statistics
from .config import (
    ARTIFACTS_DIR,
    CV_RANDOM_STATE,
    DATA_FILE,
    METADATA_FILE,
    METRICS_FILE,
    MODEL_FILE,
    N_SPLITS,
    RANDOM_STATE,
    TEST_SIZE,
)
from .features import (
    FEATURE_COLUMNS,
    TARGET,
    build_for,
    feature_importances,
    grouped_importances,
    linear_coefficients,
)

#: The feature set the original notebook used -- kept so the benchmark can
#: reproduce the published baseline on exactly the same footing.
BASELINE_NUMERIC = ["total_sqft", "bath", "bhk"]
BASELINE_CATEGORICAL = ["location"]

#: Every candidate is a (estimator, hyper-parameter grid, builder) triple.
#: ``builder`` picks the encoding: ``"plain"`` for one-hot locality,
#: ``"scaling"`` for the locality x area interaction.
CANDIDATES: dict[str, dict] = {
    "baseline_linear": {
        "estimator": LinearRegression(),
        "grid": {},
        "builder": "baseline",
        "note": "The original notebook's recipe: area + rooms + one-hot locality.",
    },
    "linear_regression": {
        "estimator": LinearRegression(),
        "grid": {},
        "builder": "plain",
        "note": "Same encoding as the baseline, with the extra features.",
    },
    "ridge": {
        "estimator": Ridge(),
        "grid": {"model__alpha": [0.1, 1.0, 10.0, 100.0]},
        "builder": "plain",
    },
    "lasso": {
        "estimator": Lasso(),
        "grid": {"model__alpha": [0.1, 1.0, 10.0]},
        "builder": "plain",
    },
    "random_forest": {
        "estimator": RandomForestRegressor(
            random_state=RANDOM_STATE, n_estimators=200, n_jobs=1
        ),
        "grid": {"model__max_depth": [None, 15], "model__min_samples_leaf": [1, 3]},
        "builder": "plain",
    },
    "extra_trees": {
        "estimator": ExtraTreesRegressor(
            random_state=RANDOM_STATE, n_estimators=200, n_jobs=1
        ),
        "grid": {"model__max_depth": [None, 15], "model__min_samples_leaf": [1, 3]},
        "builder": "plain",
    },
    "gradient_boosting": {
        "estimator": GradientBoostingRegressor(random_state=RANDOM_STATE),
        "grid": {
            "model__n_estimators": [300],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [3],
        },
        "builder": "plain",
    },
    "hist_gradient_boosting": {
        "estimator": HistGradientBoostingRegressor(random_state=RANDOM_STATE),
        "grid": {
            "model__learning_rate": [0.05, 0.1],
            "model__max_leaf_nodes": [31, 63],
        },
        "builder": "plain",
    },
    "local_scaling_linear": {
        "estimator": LinearRegression(),
        "grid": {},
        "builder": "scaling",
        "note": "Every locality learns its own price slope, not just an offset.",
    },
    "local_scaling_ridge": {
        "estimator": Ridge(),
        "grid": {"model__alpha": [0.1, 1.0, 10.0, 100.0]},
        "builder": "scaling",
    },
    "local_scaling_lasso": {
        "estimator": Lasso(),
        "grid": {"model__alpha": [0.1, 1.0, 10.0, 100.0]},
        "builder": "scaling",
    },
}

BASELINE_MODEL = "baseline_linear"

#: Seeds used for the stability check. A single holdout split on heavy-tailed
#: price data is noisy, so the headline numbers are also reported as a mean
#: over several independent splits.
STABILITY_SEEDS = (10, 42, 0, 1, 7)


def _build_pipeline(name: str, config: dict):
    """Build the pipeline for a candidate according to its encoding."""
    builder = config["builder"]
    if builder == "baseline":
        return build_for(
            config["estimator"],
            numeric=BASELINE_NUMERIC,
            categorical=BASELINE_CATEGORICAL,
        )
    if builder == "scaling":
        return build_for(config["estimator"], local_scaling=True)
    return build_for(config["estimator"])


def _metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    """Standard regression metrics for prices expressed in INR lakh."""
    return {
        "r2": round(float(r2_score(y_true, y_pred)), 6),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 6),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 6),
    }


def _confidence_label(r2: float) -> str:
    if r2 >= 0.9:
        return "high"
    if r2 >= 0.8:
        return "medium"
    return "low"


def benchmark_models(
    features: pd.DataFrame, target: pd.Series, verbose: bool = True
) -> tuple[list[dict], str, GridSearchCV, tuple]:
    """Fit every candidate with a grid search and score it on the holdout set.

    The winner is chosen on mean cross-validated R² -- never on the holdout
    score, which would leak the test set into model selection.

    Returns the benchmark table, the winner's name, the fitted search object
    for the winner, and the train/test split.
    """
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    cv = ShuffleSplit(
        n_splits=N_SPLITS, test_size=TEST_SIZE, random_state=CV_RANDOM_STATE
    )

    results: list[dict] = []
    fitted: dict[str, GridSearchCV] = {}

    for name, config in CANDIDATES.items():
        pipeline = _build_pipeline(name, config)
        search = GridSearchCV(
            pipeline,
            config["grid"],
            cv=cv,
            scoring="r2",
            n_jobs=-1,
            error_score="raise",
        )
        try:
            search.fit(x_train, y_train)
        except Exception as exc:  # pragma: no cover - defensive
            if verbose:
                print(f"  {name:<22} FAILED: {exc}", flush=True)
            results.append(
                {
                    "model": name,
                    "status": "failed",
                    "error": str(exc),
                    "cv_r2_mean": float("nan"),
                    "cv_r2_std": float("nan"),
                    "holdout_r2": float("nan"),
                    "holdout_rmse": float("nan"),
                    "holdout_mae": float("nan"),
                }
            )
            continue

        predictions = search.predict(x_test)
        holdout = _metrics(y_test, predictions)
        cv_scores = [float(score) for score in search.cv_results_["mean_test_score"]]

        results.append(
            {
                "model": name,
                "status": "ok",
                "note": config.get("note", ""),
                "best_params": dict(search.best_params_),
                "cv_r2_mean": round(float(np.mean(cv_scores)), 6),
                "cv_r2_std": round(float(np.std(cv_scores)), 6),
                "cv_r2_scores": [round(score, 6) for score in cv_scores],
                "holdout_r2": holdout["r2"],
                "holdout_rmse": holdout["rmse"],
                "holdout_mae": holdout["mae"],
            }
        )
        fitted[name] = search

        if verbose:
            print(
                f"  {name:<22} cv R2={results[-1]['cv_r2_mean']:.4f} "
                f"holdout R2={holdout['r2']:.4f} RMSE={holdout['rmse']:.2f}",
                flush=True,
            )

    successful = [result for result in results if result["status"] == "ok"]
    if not successful:
        raise RuntimeError("Every candidate model failed to train.")

    winner_name = max(successful, key=lambda item: item["cv_r2_mean"])["model"]
    return results, winner_name, fitted[winner_name], (x_train, x_test, y_train, y_test)


def stability_check(
    features: pd.DataFrame, target: pd.Series, names: list[str], verbose: bool = True
) -> dict:
    """Score the named candidates across several independent holdout splits.

    One split of heavy-tailed price data is not enough to publish a number
    from, so the same candidates are re-fit on several seeds and the mean and
    spread are reported alongside the headline figure.
    """
    scores: dict[str, list[float]] = {name: [] for name in names}

    for seed in STABILITY_SEEDS:
        x_train, x_test, y_train, y_test = train_test_split(
            features, target, test_size=TEST_SIZE, random_state=seed
        )
        for name in names:
            config = CANDIDATES[name]
            pipeline = _build_pipeline(name, config)
            if config["grid"]:
                search = GridSearchCV(
                    pipeline,
                    config["grid"],
                    cv=ShuffleSplit(
                        n_splits=N_SPLITS,
                        test_size=TEST_SIZE,
                        random_state=CV_RANDOM_STATE,
                    ),
                    scoring="r2",
                    n_jobs=-1,
                    error_score="raise",
                )
                search.fit(x_train, y_train)
                model = search.best_estimator_
            else:
                model = pipeline.fit(x_train, y_train)
            scores[name].append(float(r2_score(y_test, model.predict(x_test))))

    summary = {}
    for name, values in scores.items():
        summary[name] = {
            "seeds": list(STABILITY_SEEDS),
            "r2_scores": [round(value, 6) for value in values],
            "r2_mean": round(float(np.mean(values)), 6),
            "r2_std": round(float(np.std(values)), 6),
            "r2_min": round(float(np.min(values)), 6),
            "r2_max": round(float(np.max(values)), 6),
        }
        if verbose:
            entry = summary[name]
            print(
                f"  {name:<22} mean R2={entry['r2_mean']:.4f} "
                f"(min {entry['r2_min']:.4f}, max {entry['r2_max']:.4f})",
                flush=True,
            )
    return summary


def train(
    dataset_path: str | Path | None = None,
    artifacts_dir: str | Path | None = None,
    verbose: bool = True,
) -> dict:
    """Run the full pipeline and write the artifacts. Returns the metadata."""
    dataset_path = Path(dataset_path) if dataset_path else DATA_FILE
    artifacts_dir = Path(artifacts_dir) if artifacts_dir else ARTIFACTS_DIR
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"Loading dataset from {dataset_path}", flush=True)
    raw = load_raw_dataset(str(dataset_path))

    if verbose:
        print("Cleaning dataset...", flush=True)
    cleaned = clean_dataset(raw)
    if verbose:
        print(
            f"  {len(raw)} raw rows -> {len(cleaned)} usable rows, "
            f"{cleaned['location'].nunique()} localities",
            flush=True,
        )

    features = cleaned[FEATURE_COLUMNS]
    target = cleaned[TARGET]

    if verbose:
        print("Benchmarking models...", flush=True)
    results, winner_model_name, winner_search, (x_train, x_test, y_train, y_test) = (
        benchmark_models(features, target, verbose=verbose)
    )

    winner_class = winner_search.best_estimator_.named_steps["model"].__class__.__name__
    winner_result = next(
        result for result in results if result["model"] == winner_model_name
    )

    best_pipeline = winner_search.best_estimator_
    test_predictions = best_pipeline.predict(x_test)
    holdout = _metrics(y_test, test_predictions)
    train_predictions = best_pipeline.predict(x_train)
    train_metrics = _metrics(y_train, train_predictions)

    # Residuals drive the confidence band shown next to each estimate.
    residuals = np.asarray(y_test) - np.asarray(test_predictions)
    residual_p05 = float(np.percentile(residuals, 5))
    residual_p95 = float(np.percentile(residuals, 95))

    baseline_result = next(
        result for result in results if result["model"] == BASELINE_MODEL
    )

    if verbose:
        print("Stability check across seeds...", flush=True)
    stability = stability_check(
        features,
        target,
        [BASELINE_MODEL, "linear_regression", winner_model_name],
        verbose=verbose,
    )

    importances = feature_importances(best_pipeline)
    if not importances:
        importances = linear_coefficients(best_pipeline)
    grouped = grouped_importances(best_pipeline)

    known_locations = sorted(
        location for location in cleaned["location"].unique() if location != "other"
    )

    metadata = {
        "model_name": winner_model_name,
        "model_class": winner_class,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
        "metrics": {
            **holdout,
            "cv_r2_mean": winner_result["cv_r2_mean"],
            "cv_r2_std": winner_result["cv_r2_std"],
            "cv_r2_scores": winner_result.get("cv_r2_scores", []),
            "train_r2": train_metrics["r2"],
            "n_train": int(len(x_train)),
            "n_test": int(len(y_test)),
            "price_unit": "lakh",
            "confidence": _confidence_label(holdout["r2"]),
        },
        "baseline": {
            "model": BASELINE_MODEL,
            "cv_r2_mean": baseline_result["cv_r2_mean"],
            "holdout_r2": baseline_result["holdout_r2"],
            "holdout_rmse": baseline_result["holdout_rmse"],
            "holdout_mae": baseline_result["holdout_mae"],
            "published_holdout_r2": 0.8407,
        },
        "improvement": {
            "r2_delta": round(holdout["r2"] - baseline_result["holdout_r2"], 6),
            "rmse_delta": round(baseline_result["holdout_rmse"] - holdout["rmse"], 6),
        },
        "stability": stability,
        "benchmark": results,
        "best_params": winner_result.get("best_params", {}),
        "residual_quantiles": {
            "p05": round(residual_p05, 6),
            "p95": round(residual_p95, 6),
        },
        "locations": known_locations,
        "feature_importances": importances,
        "grouped_importances": grouped,
        "location_stats": [
            stat for stat in location_statistics(cleaned) if stat["location"] != "other"
        ],
        "dataset": {
            "rows_raw": int(len(raw)),
            "rows_used": int(len(cleaned)),
            "locations": int(len(known_locations)),
            "features": list(FEATURE_COLUMNS),
            "source": dataset_path.name,
        },
        "defaults": {
            # The exact median the pipeline's imputer uses, so a request
            # that omits the balcony is filled the same way training filled
            # it. Kept as a float: truncating would disagree with the
            # imputer whenever the median is not a whole number.
            "balcony": float(cleaned["balcony"].median()),
            "ready_to_move": 1,
        },
    }

    model_path = artifacts_dir / MODEL_FILE.name
    joblib.dump(best_pipeline, model_path)
    (artifacts_dir / METRICS_FILE.name).write_text(
        json.dumps({"models": results, "winner": winner_model_name}, indent=2),
        encoding="utf-8",
    )
    (artifacts_dir / METADATA_FILE.name).write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    if verbose:
        print(f"\nWinner: {winner_model_name}", flush=True)
        print(
            f"  holdout R2={holdout['r2']:.4f}  RMSE={holdout['rmse']:.2f} lakh  "
            f"MAE={holdout['mae']:.2f} lakh",
            flush=True,
        )
        print(
            f"  baseline ({BASELINE_MODEL}) holdout R2="
            f"{baseline_result['holdout_r2']:.4f} "
            f"RMSE={baseline_result['holdout_rmse']:.2f} lakh",
            flush=True,
        )
        print(f"  artifacts written to {artifacts_dir}", flush=True)

    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=None, help="path to the raw CSV")
    parser.add_argument("--artifacts", default=None, help="output directory")
    parser.add_argument("--quiet", action="store_true", help="suppress progress output")
    args = parser.parse_args(argv)

    train(
        dataset_path=args.dataset,
        artifacts_dir=args.artifacts,
        verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
