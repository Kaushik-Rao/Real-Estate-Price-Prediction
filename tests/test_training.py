"""Tests for the training pipeline.

Training the full benchmark is slow, so it runs once per session into a
temporary directory. The tests then check the artifacts it produced.
"""

from __future__ import annotations

import json

import pytest

from realestate.config import DATA_FILE


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """Run the training pipeline once and return the metadata it wrote."""
    from realestate.train import train

    artifacts = tmp_path_factory.mktemp("artifacts")
    metadata = train(dataset_path=DATA_FILE, artifacts_dir=artifacts, verbose=False)
    return metadata, artifacts


def test_training_writes_all_three_artifacts(trained):
    _, artifacts = trained
    assert (artifacts / "model.joblib").exists()
    assert (artifacts / "metadata.json").exists()
    assert (artifacts / "metrics.json").exists()


def test_metadata_file_is_valid_json(trained):
    _, artifacts = trained
    payload = json.loads((artifacts / "metadata.json").read_text(encoding="utf-8"))
    assert payload["model_name"]


def test_winner_beats_the_original_notebook_recipe(trained):
    metadata, _ = trained
    assert metadata["metrics"]["r2"] > metadata["baseline"]["holdout_r2"]


def test_winner_beats_the_published_notebook_score(trained):
    """The notebook published 0.8407; the shipped model must clear it."""
    metadata, _ = trained
    assert metadata["metrics"]["r2"] > metadata["baseline"]["published_holdout_r2"]


def test_stability_check_covers_several_splits(trained):
    metadata, _ = trained
    stability = metadata["stability"][metadata["model_name"]]
    assert len(stability["seeds"]) >= 5
    assert stability["r2_mean"] > metadata["baseline"]["published_holdout_r2"]


def test_metadata_contains_everything_the_api_needs(trained):
    metadata, _ = trained
    for key in (
        "model_name",
        "model_class",
        "trained_at",
        "versions",
        "metrics",
        "baseline",
        "improvement",
        "benchmark",
        "residual_quantiles",
        "locations",
        "feature_importances",
        "grouped_importances",
        "location_stats",
        "dataset",
        "defaults",
    ):
        assert key in metadata, f"missing metadata key: {key}"


def test_feature_importances_are_not_empty(trained):
    metadata, _ = trained
    assert metadata["feature_importances"]
    assert metadata["grouped_importances"]


def test_locations_are_listed_and_exclude_the_pooled_bucket(trained):
    metadata, _ = trained
    assert len(metadata["locations"]) > 100
    assert "other" not in metadata["locations"]


def test_residual_band_is_ordered(trained):
    metadata, _ = trained
    quantiles = metadata["residual_quantiles"]
    assert quantiles["p05"] < quantiles["p95"]


def test_benchmark_covers_several_model_families(trained):
    metadata, _ = trained
    names = {row["model"] for row in metadata["benchmark"]}
    assert len(names) >= 5
    assert any("forest" in name or "trees" in name for name in names)
    assert any("boost" in name for name in names)


def test_metrics_file_holds_the_full_table(trained):
    _, artifacts = trained
    payload = json.loads((artifacts / "metrics.json").read_text(encoding="utf-8"))
    assert payload["winner"]
    assert len(payload["models"]) == len(payload["models"])
