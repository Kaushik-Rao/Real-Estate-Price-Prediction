"""Tests for the dataset cleaning functions."""

from __future__ import annotations

import pandas as pd
import pytest

from realestate.cleaning import (
    clean_dataset,
    collapse_rare_locations,
    extract_bhk,
    location_statistics,
    parse_balcony,
    parse_total_sqft,
    remove_bhk_outliers,
    remove_price_per_sqft_outliers,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1500", 1500.0),
        ("1500 - 2000", 1750.0),
        ("  800 - 1200  ", 1000.0),
        (900, 900.0),
        (950.5, 950.5),
    ],
)
def test_parse_total_sqft_handles_the_shapes_in_the_dataset(raw, expected):
    assert parse_total_sqft(raw) == expected


@pytest.mark.parametrize("raw", ["n/a", "", None, "not a number", "-"])
def test_parse_total_sqft_returns_none_for_unparseable_values(raw):
    assert parse_total_sqft(raw) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("3 BHK", 3),
        ("4 Bedroom", 4),
        ("1 RK", 1),
        ("2 BHK", 2),
    ],
)
def test_extract_bhk_covers_every_size_format(raw, expected):
    assert extract_bhk(raw) == expected


@pytest.mark.parametrize("raw", ["", None, "unknown"])
def test_extract_bhk_returns_none_when_it_cannot_parse(raw):
    assert extract_bhk(raw) is None


def test_parse_balcony_returns_nan_for_missing_values():
    assert pd.isna(parse_balcony(None))
    assert parse_balcony("2") == 2.0


def test_collapse_rare_locations_pools_the_tail_into_other():
    frame = pd.DataFrame(
        {
            "location": ["Big"] * 12 + ["Tiny"] * 3 + ["Small"] * 2,
        }
    )
    collapsed = collapse_rare_locations(frame, min_count=10)
    counts = collapsed["location"].value_counts().to_dict()
    assert counts["Big"] == 12
    assert counts["other"] == 5
    assert "Tiny" not in counts


def test_collapse_rare_locations_leaves_common_locations_alone():
    frame = pd.DataFrame({"location": ["A"] * 11 + ["B"] * 11})
    collapsed = collapse_rare_locations(frame, min_count=10)
    assert set(collapsed["location"]) == {"A", "B"}


def test_remove_price_per_sqft_outliers_drops_extreme_values():
    frame = pd.DataFrame(
        {
            "location": ["A"] * 5 + ["A"],
            "price_per_sqft": [100.0, 101.0, 99.0, 100.5, 99.5, 10_000.0],
        }
    )
    cleaned = remove_price_per_sqft_outliers(frame)
    assert len(cleaned) == 5
    assert 10_000.0 not in cleaned["price_per_sqft"].tolist()


def test_remove_bhk_outliers_drops_a_bhk_cheaper_than_the_previous_one():
    frame = pd.DataFrame(
        {
            "location": ["A"] * 7,
            "bhk": [2] * 6 + [3],
            "price_per_sqft": [100.0] * 6 + [1.0],
        }
    )
    cleaned = remove_bhk_outliers(frame)
    assert len(cleaned) == 6


def test_location_statistics_are_sorted_by_price_per_square_foot():
    frame = pd.DataFrame(
        {
            "location": ["A"] * 3 + ["B"] * 3,
            "price_per_sqft": [100.0, 110.0, 90.0, 500.0, 520.0, 480.0],
            "price": [10.0, 11.0, 9.0, 50.0, 52.0, 48.0],
        }
    )
    stats = location_statistics(frame)
    assert [stat["location"] for stat in stats] == ["B", "A"]
    assert stats[0]["count"] == 3
    assert stats[0]["median_price_per_sqft"] == 500.0


@pytest.fixture(scope="module")
def cleaned():
    from realestate.cleaning import load_raw_dataset

    return clean_dataset(load_raw_dataset())


def test_cleaned_frame_has_no_missing_values(cleaned):
    """Every required value is present.

    ``balcony`` is the one exception: a listing may simply not state how many
    balconies it has, and that is filled in by the pipeline's imputer rather
    than by throwing the whole property away.
    """
    from realestate.features import FEATURE_COLUMNS

    required = [
        column
        for column in FEATURE_COLUMNS
        if column not in ("balcony", "ready_to_move")
    ]
    assert cleaned[required].isnull().sum().sum() == 0


def test_cleaned_frame_only_lacks_balconies(cleaned):
    from realestate.features import FEATURE_COLUMNS

    missing = cleaned[FEATURE_COLUMNS].isnull().sum()
    assert set(missing[missing > 0].index) <= {"balcony"}


def test_cleaned_frame_keeps_the_expected_columns(cleaned):
    for column in ("total_sqft", "bath", "bhk", "balcony", "location", "price"):
        assert column in cleaned.columns


def test_cleaned_frame_has_a_sane_price_range(cleaned):
    assert cleaned["price"].min() > 0
    assert cleaned["price"].max() < 10_000


def test_cleaned_frame_excludes_impossible_bathroom_counts(cleaned):
    assert (cleaned["bath"] <= cleaned["bhk"] + 2).all()


def test_cleaned_frame_drops_properties_that_are_too_small_for_their_rooms(cleaned):
    assert (cleaned["sqft_per_bhk"] >= 350).all()
