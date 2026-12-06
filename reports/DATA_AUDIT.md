# Data audit — Food Demand Forecasting

## Source and task framing

The project uses the Analytics Vidhya Food Demand Forecasting dataset. The target column is `num_orders`, representing order count for a meal at a fulfillment center in a given week. The competition-style test period covers weeks 146–155. The product is therefore framed as weekly demand forecasting, not direct food-waste measurement.

Source: https://www.kaggle.com/datasets/kannanaikkal/food-demand-forecasting

## Dataset dimensions

| File | Rows | Columns |
|---|---:|---:|
| train.csv | 456,548 | 9 |
| test.csv | 32,573 | 8 |
| meal_info.csv | 51 | 3 |
| fulfilment_center_info.csv | 77 | 5 |
| sample_submission.csv | 32,573 | 2 |

The training data spans weeks 1–145 and contains 3,597 distinct fulfillment-center × meal series. Metadata covers 51 meal IDs and 77 fulfillment centers.

## Data quality checks

- Training target: `num_orders`
- Missing values in the nine training columns: 0
- Exact duplicate training rows: 0
- Target minimum: 13
- Target median: 136
- Target mean: 261.87
- Target standard deviation: 395.92
- Target maximum: 24,299

The mean is substantially higher than the median and the maximum is large relative to the median. This indicates a right-skewed target distribution and motivates log1p target transformation and reporting both absolute and log-scale error metrics.

## Modeling implications

- Records are indexed by week and by center-meal combination; a random split would mix future and past observations.
- Validation is chronological, with a training cutoff at week 130 and validation over weeks 131–145.
- Lag features are generated within each center-meal series using only prior observed targets.
- The test horizon is 10 weeks. Since future `num_orders` values are unknown, predictions are generated recursively across weeks 146–155.
- The source does not include prepared quantity, actual discarded food, recipe ingredient quantities, or inventory. Consequently, this dataset supports demand forecasting and planning, not direct waste quantification.

## Figures

- `figures/weekly_orders.png`
- `figures/orders_by_category.png`
- `figures/top_centers.png`

## Reproducibility

Run `python -m ml.eda` from the repository root to regenerate the figures and `reports/eda_summary.json`. Run `python -m ml.train` to generate validation metrics, the final serialized model, and the 10-week forecast output.
