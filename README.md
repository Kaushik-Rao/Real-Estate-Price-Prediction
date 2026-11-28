# Real Estate Price Prediction

[![Live demo](https://img.shields.io/badge/live%20demo-↗-7c5cff?style=flat-square&logo=vercel&logoColor=white)](https://real-estate-price-prediction-chi.vercel.app)
[![API docs](https://img.shields.io/badge/API-docs-00c896?style=flat-square&logo=fastapi&logoColor=white)](https://real-estate-price-prediction-chi.vercel.app/docs)
[![CI](https://github.com/Kaushik-Rao/Real-Estate-Price-Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/Kaushik-Rao/Real-Estate-Price-Prediction/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12-3776ab?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-c9a227?style=flat-square)](LICENSE)

**Live site:** https://real-estate-price-prediction-chi.vercel.app

A machine-learning house-price estimator for Bengaluru, served by a typed FastAPI
backend and a zero-build web interface. Instead of learning one average price
curve for the whole city, the model learns a **separate price curve per
locality** — so it knows that a square foot in Whitefield and a square foot in
Rajaji Nagar are not worth the same thing.

| | Original recipe | This project |
|---|---|---|
| Holdout R² | 0.774 (0.841 published) | **0.886** |
| RMSE | ₹50.81 Lakh | **₹36.07 Lakh** |
| MAE | ₹18.65 Lakh | **₹15.16 Lakh** |
| API | Flask, no input validation | FastAPI, typed + validated, auto docs |
| Tests | none | 58 passing |
| Deployment | 404 (no entrypoint) | Live on Vercel |

---

## What it does

- **Estimates a price** from four inputs: locality, built-up area, bedrooms and
  bathrooms.
- **Shows a range, not just a number** — the 5th–95th percentile of the errors
  the model actually made on held-out listings.
- **Compares localities** — the same home priced across the top twelve
  neighbourhoods, in one request.
- **Explains itself** — a grouped feature-importance chart and the full
  benchmark table are rendered from the live API, not hardcoded into the page.
- **Refuses to guess** — an unknown locality returns `404` with the nearest
  known names, instead of a confident price for a place the model never saw.

---

## The idea: a price slope per locality

The original notebook one-hot encoded the locality, which lets the model learn a
*starting price* per area but forces every area to grow at the same rate as
area increases. That is wrong for a city like Bengaluru: a square foot costs
more in a premium locality *and* stays premium as the flat gets bigger.

This project encodes each locality as a pair of features:

```
one_hot(locality)          -> the locality's base price
one_hot(locality) × area   -> the locality's price per square foot
```

so the model fits one intercept **and** one slope per neighbourhood. That
single change is worth about **+0.09 R²**, consistently across every split
tried. The tree models lose to the linear ones here for the same reason — a
tree cannot extrapolate a price curve to an area it has never seen, but a
per-locality slope can.

### Stability matters more than one lucky split

A 20% holdout on heavy-tailed price data is very noisy. The original notebook
published R² 0.8407; that number came from one split (`random_state=10`). On a
different split the same recipe scores 0.774. So the winner here is chosen on
**mean cross-validated R²**, and its score is then re-checked across five
independent splits:

| Model | Mean R² (5 splits) | Min | Max |
|---|---|---|---|
| `baseline_linear` (original recipe) | 0.8148 | 0.7740 | 0.8375 |
| `linear_regression` | 0.8239 | 0.7896 | 0.8599 |
| **`local_scaling_ridge`** (shipped) | **0.8914** | 0.8567 | 0.9219 |

The shipped model's *worst* split (0.8567) still beats the baseline's *best*
split (0.8375).

---

## Benchmark

Eleven candidates, all trained on the same cleaned data with the same splits.
The winner is picked on mean CV R², never on the holdout.

| Model | Mean CV R² | Holdout R² | RMSE (₹ Lakh) | MAE (₹ Lakh) |
|---|---|---|---|---|
| `baseline_linear` — original recipe | 0.8592 | 0.7740 | 50.81 | 18.65 |
| `linear_regression` | 0.8572 | 0.7896 | 49.03 | 18.46 |
| `ridge` | 0.8178 | 0.7887 | 49.13 | 18.46 |
| `lasso` | 0.7457 | 0.7474 | 53.72 | 21.40 |
| `random_forest` | 0.7986 | 0.6530 | 62.96 | 17.31 |
| `extra_trees` | 0.8092 | 0.7233 | 56.22 | 16.61 |
| `gradient_boosting` | 0.8477 | 0.6837 | 60.11 | 18.57 |
| `hist_gradient_boosting` | 0.7363 | 0.6657 | 61.80 | 20.51 |
| `local_scaling_linear` | 0.8901 | 0.9122 | 31.67 | 14.97 |
| **`local_scaling_ridge`** ← shipped | **0.8940** | **0.8861** | **36.07** | **15.16** |
| `local_scaling_lasso` | 0.6303 | 0.9003 | 33.75 | 15.22 |

> The shipped model is the *evaluated* model — it is not refit on the full
> dataset afterwards. Every number above describes the artifact that is
> actually running in production.

### What drives the price

Grouped absolute coefficients, normalised so the largest group is 1.0:

| Group | Importance |
|---|---|
| Locality price slope | 1.000 |
| Locality base price | 0.370 |
| Total area | 0.123 |
| Bathrooms | 0.012 |
| Bedrooms | 0.007 |
| Area per bedroom | 0.007 |
| Ready to move | 0.0004 |
| Balconies | 0.0004 |

Location dominates — which is exactly the point of the model.

---

## Tech stack

- **Language**: Python 3.11+ (deployed on 3.12)
- **ML**: scikit-learn 1.9 (`Pipeline`, `ColumnTransformer`, `GridSearchCV`), pandas, NumPy
- **API**: FastAPI 0.165, Pydantic v2, Uvicorn
- **Frontend**: vanilla HTML/CSS/JS — no framework, no build step, no chart library
- **Storage**: `joblib` artifact + JSON metadata
- **Tooling**: pytest, Ruff, GitHub Actions
- **Deployment**: Vercel (FastAPI preset) or Docker

---

## Getting started

### Prerequisites

- Python 3.11 or newer

### Installation

```bash
git clone https://github.com/Kaushik-Rao/Real-Estate-Price-Prediction.git
cd Real-Estate-Price-Prediction
python -m venv .venv
```

Activate it, then install the dependencies:

```bash
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

```bash
pip install -r requirements.txt          # runtime
pip install -r requirements-dev.txt      # pytest + ruff
```

### Train the model

The committed `artifacts/` are already trained, so this is only needed if you
change the data or the code:

```bash
python -m realestate.train
```

It prints the benchmark table and rewrites `artifacts/model.joblib`,
`artifacts/metadata.json` and `artifacts/metrics.json`.

### Run the app

```bash
uvicorn realestate.api:app --reload --port 8000
```

- Web interface → http://localhost:8000
- Interactive API docs → http://localhost:8000/docs

One process serves both the API and the static interface.

### Run the tests

```bash
pytest -q          # 58 tests
ruff check .       # lint
```

---

## API

Every endpoint is available under `/api/...` and also unprefixed, so the same
service works behind any router.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Liveness, model name, current R² |
| `GET` | `/api/locations` | The 240 localities the model knows |
| `POST` | `/api/predict` | Estimate one property, with a price range |
| `POST` | `/api/compare` | Price the same configuration across localities |
| `GET` | `/api/metrics` | Benchmark table, importances, locality stats |
| `GET` | `/docs` | Swagger UI |

### `POST /api/predict`

```bash
curl -X POST https://real-estate-price-prediction-chi.vercel.app/api/predict \
  -H "content-type: application/json" \
  -d '{"location":"Whitefield","total_sqft":1500,"bhk":3,"bath":3}'
```

```json
{
  "location": "Whitefield",
  "total_sqft": 1500.0,
  "bhk": 3,
  "bath": 3,
  "balcony": 2,
  "ready_to_move": true,
  "estimated_price_lakh": 101.8,
  "price_range_lakh": [70.93, 141.84],
  "formatted_price": "₹1.02 Cr",
  "formatted_range": "₹70.93 Lakh – ₹1.42 Cr",
  "price_per_sqft": 6786.82,
  "confidence": "medium",
  "model": "local_scaling_ridge",
  "training_samples": 238
}
```

`balcony` and `ready_to_move` are optional and default to the values the
training pipeline imputes.

### Error handling

| Situation | Status | Response |
|---|---|---|
| Out-of-range area, rooms or empty locality | `422` | Field-level validation message |
| Unknown field in the body | `422` | Extra fields are rejected |
| Locality the model never saw | `404` | `"Did you mean: Indira Nagar, Giri Nagar, …?"` |

Unknown localities also come back with an `X-Suggested-Locations` header.

```bash
curl -X POST https://real-estate-price-prediction-chi.vercel.app/api/predict \
  -H "content-type: application/json" \
  -d '{"location":"Indiranagar","total_sqft":1800,"bhk":3,"bath":3}'
```

```json
{
  "detail": "Unknown location 'Indiranagar'. It is not in the training data, so no honest estimate can be given. Did you mean: Indira Nagar, Giri Nagar, Vijayanagar, Rajiv Nagar, Nehru Nagar?"
}
```

### `POST /api/compare`

```bash
curl -X POST https://real-estate-price-prediction-chi.vercel.app/api/compare \
  -H "content-type: application/json" \
  -d '{"location":"Indira Nagar","total_sqft":1800,"bhk":3,"bath":3}'
```

Returns the same configuration priced across the top localities, each flagged
with `is_selected` — this is what drives the comparison chart in the UI.

---

## Project structure

```
Real-Estate-Price-Prediction/
├── app.py                    # Vercel entrypoint: from realestate.api import app
├── realestate/
│   ├── config.py             # Paths and constants, resolved relative to the package
│   ├── cleaning.py           # Parsing, rare-location collapsing, outlier filters
│   ├── features.py           # Pipelines + the per-locality slope encoder
│   ├── train.py              # Benchmark, stability check, artifact generation
│   ├── inference.py          # Load artifacts, predict, compare, explain
│   └── api.py                # FastAPI app factory, schemas, routes
├── public/                   # Zero-build interface (Vercel serves this from its CDN)
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── artifacts/                # Committed, regenerated by python -m realestate.train
│   ├── model.joblib
│   ├── metadata.json
│   └── metrics.json
├── tests/                    # 58 pytest tests
│   ├── test_cleaning.py
│   ├── test_training.py
│   └── test_api.py
├── RealEstatePredictionModel.ipynb   # The original EDA notebook
├── Bengaluru_House_Data.csv          # The dataset
├── Dockerfile  docker-compose.yml
├── vercel.json  pyproject.toml
└── .github/workflows/ci.yml
```

---

## How the pipeline works

```
Bengaluru_House_Data.csv
        │  13,320 raw rows
        ▼
  clean_dataset()                    parse "1,500 - 2,000" → 1,750 sq ft
        │                            read "3 BHK" / "4 Bedroom" / "1 RK"
        │                            drop localities with < 10 listings → "other"
        │                            drop per-locality price-per-sqft outliers
        │  7,020 usable rows · 240 localities
        ▼
  ColumnTransformer
        │  numerics  → median impute → standardise
        │  locality  → one-hot + one-hot × area (the per-locality slope)
        │  binary    → one-hot
        ▼
  GridSearchCV over 11 candidates  → winner by mean CV R²
        ▼
  artifacts/model.joblib + metadata.json
        ▼
  FastAPI → /api/predict  →  the web interface
```

Notes on correctness:

- **`price_per_sqft` is never a feature.** It is derived from the target, so it
  is used only to filter outliers.
- **Paths resolve relative to the package**, not the current working directory,
  so the service works no matter where it is launched from.
- **The shipped artifact is the evaluated artifact** — no refit on the full
  dataset that would invalidate the published metrics.
- **`area_type` was dropped** — 94% of listings are "Super built-up Area", so it
  would have forced the API to invent a value at inference time. `ready_to_move`
  was kept because it is a genuine user input.

---

## Deployment

### Vercel (production)

The app runs at **https://real-estate-price-prediction-chi.vercel.app** and
deploys from the `main` branch — every push triggers a new build.

The project uses Vercel's FastAPI framework preset, so a single `app.py` at the
repo root serves the API while `public/` is promoted to the CDN. `vercel.json`
pins the runtime and excludes the tests, notebook and dataset from the bundle.

### Docker

```bash
docker compose up --build
curl http://localhost:8000/api/health
```

The image runs as a non-root user and ships a health check that polls
`/api/health`.

### Continuous integration

Every push runs three job groups on GitHub Actions — five runners in total:

1. **Lint** — `ruff check .`
2. **Test** — the full suite on Python 3.11, 3.12 and 3.13
3. **Train** — retrains the model from scratch and **fails the build** if the
   winner's holdout R² or its five-split mean drops below the published
   baseline of 0.8407, then uploads the benchmark table as an artifact

---

## Dataset

`Bengaluru_House_Data.csv` — 13,320 property listings with price in ₹ lakhs,
as published on Kaggle. It ships with the repository, and the notebook
`RealEstatePredictionModel.ipynb` contains the original exploratory analysis
that this project was rebuilt from.

The dataset is a snapshot of listings from 2015–2018, so the prices reflect
that period rather than today's market. The model is a demonstration of
technique, not a valuation tool.

---

## License

MIT License — feel free to use it for your portfolio.
