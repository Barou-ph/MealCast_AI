# MealCast AI — Weekly Meal Demand Forecasting

**HUIT Data Science Challenge 2026**  
**Project focus:** Forecast weekly meal orders for fulfillment-center × meal combinations over weeks 146–155.

MealCast AI is a full-stack data-science prototype built around the public Food Demand Forecasting dataset (Analytics Vidhya). It provides an exploratory dashboard, trained ML pipeline, recursive multi-week forecasts, and a FastAPI + React interface.

## 1. What the project predicts

The target is **`num_orders` (number of meal orders)**. The model does not directly predict food waste, kilograms of ingredients, or portions discarded. It supports better production/procurement planning by forecasting demand. Any conversion from predicted orders to ingredient quantities requires additional portion-size, recipe-yield, inventory, and operational data.

## 2. Dataset

Place the five original CSV files in `data/raw/`:

| File | Rows | Purpose |
|---|---:|---|
| `train.csv` | 456,548 | Historical labeled observations, weeks 1–145 |
| `test.csv` | 32,573 | Unlabeled forecast rows, weeks 146–155 |
| `meal_info.csv` | 51 | Meal category and cuisine metadata |
| `fulfilment_center_info.csv` | 77 | Center location/type/operational-area metadata |
| `sample_submission.csv` | 32,573 | Required output schema (`id`, `num_orders`) |

The raw CSV files supplied with this repository are preserved unchanged. Source: Analytics Vidhya, Food Demand Forecasting dataset:
https://www.kaggle.com/datasets/kannanaikkal/food-demand-forecasting

## 3. Repository structure

```text
MealCast_AI/
├── .venv/                         # created locally; not included in source ZIP
├── backend/
│   └── app/main.py                # FastAPI application
├── frontend/
│   ├── src/App.jsx                # React interface
│   ├── src/style.css
│   ├── package.json
│   └── vite.config.js
├── ml/
│   ├── eda.py                     # dataset profiling and figures
│   ├── pipeline.py                # features, validation, training, recursive inference
│   └── train.py                   # training entry point
├── data/
│   ├── raw/                       # original five CSV files
│   ├── processed/                 # generated intermediate data (if needed)
│   └── outputs/                   # submission.csv and forecast_detail.csv
├── models/                        # trained model + metrics/config (generated)
├── reports/
│   ├── figures/                   # EDA charts
│   ├── eda_summary.json
│   └── DATA_AUDIT.md
├── requirements.txt
└── README.md
```

## 4. Windows setup

### Python environment (one venv at repository root)

Open PowerShell in the repository root:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation for this terminal, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Run EDA

From the repository root with `.venv` active:

```powershell
python -m ml.eda
```

This writes the data profile to `reports/eda_summary.json` and figures to `reports/figures/`.

### Train, compare, and generate forecasts

```powershell
python -m ml.train
```

The pipeline:
1. Joins meal and fulfillment-center metadata.
2. Creates lag and rolling-demand features by center-meal series.
3. Uses a chronological rolling-origin validation period (weeks 131–145).
4. Compares a last-week baseline, LightGBM, and Random Forest.
5. Selects the ML model with the lower validation RMSLE (consistent with log1p target training).
6. Fits the selected model on historical labeled data.
7. Recursively predicts weeks 146–155, feeding each week's predictions into the next week's lag features.

Generated artifacts:
- `models/mealcast_demand_model.joblib`
- `models/metrics.json`
- `models/model_config.json`
- `data/outputs/submission.csv` (same two columns and row IDs as sample submission)
- `data/outputs/forecast_detail.csv`

The model is trained on `log1p(num_orders)` to reduce the influence of the highly right-skewed target; predictions are converted back with `expm1`.

### Start backend

Keep the root `.venv` active. Open terminal 1:

```powershell
uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

API health: http://127.0.0.1:8000/api/health  
Swagger docs: http://127.0.0.1:8000/docs

### Start frontend

Open terminal 2:

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.

**Why npm still exists:** Python `venv` manages backend/ML Python packages. React/Vite packages are JavaScript packages and are installed separately into `frontend/node_modules` by npm. This is expected; do not put `node_modules` into Python venv.

## 5. Model methodology

### Feature engineering
- Static categorical features: center ID, meal ID, city/region codes, center type, meal category, cuisine.
- Operating features: week, checkout price, base price, price difference/ratio, email promotion, homepage feature, operational area.
- Historical demand features per center-meal series: lag 1, lag 2, lag 4, rolling mean over 4 and 8 observations, expanding historical mean, and gap since the previous observed week.

### Validation and leakage control
- The validation split is chronological, not random.
- Training cutoff is week 130; validation covers weeks 131–145 for rows with an available lag-1 value.
- Lag features are shifted, so the current row's target is never used as an input.
- Validation simulates weekly rolling-origin operation: previously observed demand is available when forecasting the next week.
- The 10-week test horizon is recursive: predictions from an earlier test week become lag history for later test weeks.

### Metrics
MAE, RMSE, RMSLE and R² are reported. Compare the selected model with:
- Last-week baseline (`lag_1`)
- LightGBMRegressor
- RandomForestRegressor (deterministic sample up to 40k rows to keep runtime manageable)

Do not claim a model is accurate until `python -m ml.train` has completed and the actual generated `models/metrics.json` has been reviewed.

## 6. API

| Method | Route | Purpose |
|---|---|---|
| GET | `/api/health` | API and model status |
| GET | `/api/overview` | Dataset KPIs, weekly totals, categories, metrics |
| GET | `/api/items` | Meal metadata |
| GET | `/api/centers` | Fulfillment-center metadata |
| GET | `/api/analytics` | Center/category demand analytics |
| GET | `/api/model` | Validation metrics |
| POST | `/api/forecast` | Recursive forecast for a center-meal pair and week 146–155 |
| GET | `/api/predictions` | Preview generated test predictions |

## 7. Product capabilities added for the demo

- 10-week forecast path visualization for a selected center-meal series; the recursive path shows how prior predictions become later lag inputs.
- Operational signal compares the selected forecast with that series' historical mean. It is a transparent heuristic, not an automated procurement order.
- Downloadable `submission.csv` endpoint at `/api/submission/download`, preserving the supplied test ID order.
- MealCast AI vector logo at `frontend/public/mealcast-logo.svg`.

## 8. Academic and operational limitations

- The dataset contains order counts and operational descriptors; it does not include actual food discarded, ingredient weights, recipes, inventory, or portion yields.
- The product therefore forecasts demand and supports production/procurement planning; it must not claim to measure or predict actual food waste.
- Dataset observations are historical and may not represent current operations or all geographies.
- The model is a prototype and should be monitored/retrained with current operational data before real deployment.
- Forecast uncertainty is not currently represented as a prediction interval.
- The Random Forest comparison is trained on up to 40k sampled rows, while LightGBM uses up to 120k sampled rows. The final selected LightGBM model is retrained on up to 120k rows; record this when interpreting comparison results.

## 9. Demo storyline (3–5 minutes)

1. Problem: weekly demand uncertainty makes meal production and procurement difficult.
2. Data: explain the 456,548 historical rows, 77 centers, 51 meals, and 145 weeks.
3. Method: show metadata joins, lag/rolling features, chronological validation, and model comparison.
4. Demo: choose a center, meal, and future week; generate the forecast.
5. Evidence: show actual MAE/RMSE/RMSLE/R² and compare with last-week baseline.
6. Limitation: predicted orders are not measured waste; recipe and inventory data are future integrations.

## 10. Before submission

- [ ] Run EDA and inspect `reports/DATA_AUDIT.md`.
- [ ] Run training successfully and verify all generated artifacts.
- [ ] Confirm `submission.csv` has 32,573 rows, unique IDs, no negative predictions, and exact ID alignment with `sample_submission.csv`.
- [ ] Run backend health and Swagger checks.
- [ ] Run frontend build: `npm run build`.
- [ ] Test at least two different center-meal combinations and forecast weeks.
- [ ] Put actual model metrics (not placeholder estimates) into the report.
- [ ] Disclose dataset source, validation method, model limitations, and any AI assistance according to competition rules.
