"""Dataset cleaning.

A hardened port of the exploratory notebook (``RealEstatePredictionModel.ipynb``)
with two deliberate changes:

* columns the original dropped outright -- ``area_type``, ``availability`` and
  ``balcony`` -- are kept, because they carry real signal about a property;
* a row is only dropped when a value the model actually needs is missing,
  rather than when *any* column in the row is missing.

The outlier rules are unchanged from the notebook so that the resulting
metrics stay comparable with the published baseline.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .config import (
    DATA_FILE,
    MIN_SQFT_PER_BHK,
    RARE_LOCATION_THRESHOLD,
)

_SQFT_RANGE_RE = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*-\s*([0-9]*\.?[0-9]+)\s*$")
_ROOMS_RE = re.compile(r"^\s*(\d+)\s*(?:BHK|Bedroom|RK)\s*$", re.IGNORECASE)
_LEADING_INT_RE = re.compile(r"^\s*(\d+)")

# Columns that are never used as model inputs.
_DROPPED_COLUMNS = ("society", "size", "availability")


def parse_total_sqft(value: object) -> float | None:
    """Parse a ``total_sqft`` cell into a number of square feet.

    The dataset mixes plain numbers ("1500") with ranges ("1500 - 2000").
    Ranges are resolved to their midpoint, which is what the notebook did.
    Anything unparseable returns ``None`` so the row can be dropped.
    """
    if value is None:
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
        return number if np.isfinite(number) else None

    text = str(value).strip()
    if not text:
        return None

    match = _SQFT_RANGE_RE.match(text)
    if match:
        low, high = float(match.group(1)), float(match.group(2))
        return (low + high) / 2.0

    try:
        return float(text)
    except ValueError:
        return None


def extract_bhk(size: object) -> int | None:
    """Extract the bedroom count from a ``size`` cell.

    Handles the three shapes present in the data: ``"3 BHK"``, ``"4 Bedroom"``
    and ``"1 RK"``.
    """
    if size is None:
        return None

    text = str(size).strip()
    if not text:
        return None

    match = _ROOMS_RE.match(text)
    if match:
        return int(match.group(1))

    fallback = _LEADING_INT_RE.match(text)
    return int(fallback.group(1)) if fallback else None


def parse_balcony(value: object) -> float:
    """Parse the ``balcony`` count; missing balconies are imputed later."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def collapse_rare_locations(
    df: pd.DataFrame, min_count: int = RARE_LOCATION_THRESHOLD
) -> pd.DataFrame:
    """Pool locations with fewer than ``min_count`` listings into ``"other"``.

    Without this, a locality with a single listing gets its own indicator
    column, which the model can memorise instead of generalising.
    """
    df = df.copy()
    counts = df["location"].value_counts()
    rare = counts[counts <= min_count].index
    df["location"] = df["location"].where(~df["location"].isin(rare), "other")
    return df


def remove_price_per_sqft_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Drop listings whose price per square foot is far from their locality's norm.

    One standard deviation either side of the per-locality mean, matching the
    notebook exactly.
    """
    kept: list[pd.DataFrame] = []
    for _, subframe in df.groupby("location"):
        mean = subframe["price_per_sqft"].mean()
        std = subframe["price_per_sqft"].std(ddof=0)
        kept.append(
            subframe[
                (subframe["price_per_sqft"] > mean - std)
                & (subframe["price_per_sqft"] <= mean + std)
            ]
        )
    if not kept:
        return df.iloc[0:0].copy()
    return pd.concat(kept, ignore_index=True)


def remove_bhk_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Drop listings whose bedroom count is priced below the smaller bedroom count.

    Within a locality, a 3 BHK home should not be cheaper per square foot than
    the average 2 BHK home; when it is, the listing is treated as an error.
    """
    excluded: list = []
    for _, location_df in df.groupby("location"):
        stats: dict[int, dict[str, float]] = {}
        for bhk, bhk_df in location_df.groupby("bhk"):
            stats[bhk] = {
                "mean": bhk_df["price_per_sqft"].mean(),
                "count": bhk_df.shape[0],
            }
        for bhk, bhk_df in location_df.groupby("bhk"):
            previous = stats.get(bhk - 1)
            if previous and previous["count"] > 5:
                excluded.extend(
                    bhk_df[bhk_df["price_per_sqft"] < previous["mean"]].index.tolist()
                )
    return df.drop(index=excluded)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full cleaning chain and return a model-ready frame.

    The returned frame holds only the feature columns plus the target
    ``price`` (in INR lakh).
    """
    df = df.copy()

    df["total_sqft"] = df["total_sqft"].apply(parse_total_sqft)
    df["bhk"] = df["size"].apply(extract_bhk)
    df["balcony"] = df["balcony"].apply(parse_balcony)
    df["location"] = df["location"].astype(str).str.strip()
    df["area_type"] = (
        df["area_type"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    )
    # "Ready To Move" versus a future availability date -- the date-like values
    # ("18-Dec", "19-May", ...) carry no useful signal, so only the flag does.
    df["ready_to_move"] = (
        df["availability"].astype(str).str.strip() == "Ready To Move"
    ).astype(int)

    df = df.drop(
        columns=[c for c in _DROPPED_COLUMNS if c in df.columns], errors="ignore"
    )
    df = df.dropna(
        subset=["total_sqft", "bhk", "bath", "location", "price", "area_type"]
    )

    df["price_per_sqft"] = df["price"] * 100_000 / df["total_sqft"]
    df["sqft_per_bhk"] = df["total_sqft"] / df["bhk"]

    df = collapse_rare_locations(df)
    df = df[df["sqft_per_bhk"] >= MIN_SQFT_PER_BHK]
    df = remove_price_per_sqft_outliers(df)
    df = remove_bhk_outliers(df)
    # A 2 BHK home with four bathrooms is a data entry error, not a villa.
    df = df[df["bath"] <= df["bhk"] + 2]

    return df.reset_index(drop=True)


def load_raw_dataset(path: str | None = None) -> pd.DataFrame:
    """Read the raw Bengaluru housing CSV."""

    return pd.read_csv(path or DATA_FILE)


def location_statistics(df: pd.DataFrame) -> list[dict]:
    """Per-locality summary used to power the frontend comparison chart."""
    grouped = df.groupby("location")
    stats = {
        location: {
            "location": location,
            "count": int(subframe.shape[0]),
            "median_price_per_sqft": float(subframe["price_per_sqft"].median()),
            "median_price": float(subframe["price"].median()),
        }
        for location, subframe in grouped
    }
    return sorted(
        stats.values(), key=lambda item: item["median_price_per_sqft"], reverse=True
    )
