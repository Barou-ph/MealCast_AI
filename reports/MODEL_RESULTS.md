# Model validation results

## Experiment setup

- Target: `num_orders` (weekly order count).
- Chronological training cutoff: week 130.
- Validation: weeks 131–145.
- Training fold: 403,650 rows with an available lag-1 feature.
- Validation fold: 49,301 rows.
- Strategy: rolling-origin one-week-ahead validation; features for each row use earlier observed orders only.
- Target transform: `log1p`; predictions are inverse-transformed using `expm1`.
- Test inference: recursive across weeks 146–155.

## Validation results

| Method | MAE | RMSE | RMSLE | R² |
|---|---:|---:|---:|---:|
| Last-week baseline | 96.983 | 262.94 | 0.6953 | 0.4363 |
| LightGBM | 69.849 | 174.326 | 0.4838 | 0.7522 |
| Random Forest | 69.318 | 169.918 | 0.4934 | 0.7646 |

The selected model is **lightgbm**, selected by the lowest validation RMSLE. This is consistent with training on the log-transformed, right-skewed target. In this run, Random Forest has slightly lower MAE and RMSE, while LightGBM has lower RMSLE. This trade-off should be stated rather than hiding metrics that favor the comparison model.

Relative to the last-week baseline, LightGBM reduces:
- MAE by 27.98%
- RMSE by 33.7%
- RMSLE by 30.42%

## Feature importance

The final LightGBM model's gain-based feature importance is led by historical series statistics: expanding historical mean, rolling 8-observation mean, lag-1 demand and rolling 4-observation mean. Promotion and checkout price are also influential. This suggests that recent and long-run demand history is highly informative for the prediction task.

## Important interpretation

These are internal holdout validation results, not an official competition leaderboard score. The supplied `test.csv` has no ground-truth labels, so test-period accuracy cannot be calculated from this dataset alone. The final 32,573 test forecasts are saved to `data/outputs/submission.csv`, aligned to the exact ID order in `sample_submission.csv`.

LightGBM was trained on up to 120,000 sampled rows and Random Forest on up to 40,000 sampled rows for practical runtime. The final selected LightGBM model is trained on up to 120,000 historical rows. The comparison is informative but not a full exhaustive hyperparameter search.
