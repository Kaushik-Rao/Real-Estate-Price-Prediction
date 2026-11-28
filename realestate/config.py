"""Paths and constants shared across the package.

Everything is resolved relative to the *package*, never to the current working
directory. The original project opened ``./artifacts/...`` relative to the CWD,
which only worked when the server was launched from inside its own folder --
a bug that bites the moment the app is deployed anywhere else.
"""

from __future__ import annotations

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent

DATA_FILE = PROJECT_ROOT / "Bengaluru_House_Data.csv"
# The static interface. Vercel serves a root-level ``public/`` directory from
# its CDN without any help from the application, so this is the same folder
# the platform picks up on its own.
WEB_DIR = PROJECT_ROOT / "public"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_FILE = ARTIFACTS_DIR / "model.joblib"
METADATA_FILE = ARTIFACTS_DIR / "metadata.json"
METRICS_FILE = ARTIFACTS_DIR / "metrics.json"

# Locations seen fewer than this many times are pooled into "other" so that a
# handful of listings cannot become their own one-hot column.
RARE_LOCATION_THRESHOLD = 10

# A home giving up less than this many square feet per bedroom is a data error.
MIN_SQFT_PER_BHK = 350

# Prices in the dataset are expressed in INR lakh (1 lakh = 100,000 rupees).
PRICE_UNIT = "lakh"

RANDOM_STATE = 42
CV_RANDOM_STATE = 0
TEST_SIZE = 0.2
N_SPLITS = 5

# Feature defaults used when the caller does not supply an optional input.
DEFAULT_BALCONY = 2
DEFAULT_READY_TO_MOVE = True

# Input bounds enforced by the API.
MIN_TOTAL_SQFT = 100
MAX_TOTAL_SQFT = 20_000
MIN_ROOMS = 1
MAX_ROOMS = 10
