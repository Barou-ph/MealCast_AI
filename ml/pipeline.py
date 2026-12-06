
from __future__ import annotations
from pathlib import Path
import json
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_squared_log_error
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "data" / "outputs"
MODELS = ROOT / "models"

CAT_COLS = ["center_id", "meal_id", "city_code", "region_code", "center_type", "category", "cuisine"]
NUM_COLS = [
    "week", "checkout_price", "base_price", "price_diff", "price_ratio",
    "emailer_for_promotion", "homepage_featured", "op_area",
    "lag_1", "lag_2", "lag_4", "rolling_4", "rolling_8", "series_mean",
    "week_gap"
]
FEATURES = CAT_COLS + NUM_COLS

def load_data():
    train = pd.read_csv(RAW / "train.csv")
    test = pd.read_csv(RAW / "test.csv")
    meals = pd.read_csv(RAW / "meal_info.csv")
    centers = pd.read_csv(RAW / "fulfilment_center_info.csv")
    return train, test, meals, centers

def enrich(df, meals, centers):
    x = df.merge(meals, on="meal_id", how="left", validate="many_to_one")
    x = x.merge(centers, on="center_id", how="left", validate="many_to_one")
    x["price_diff"] = x["checkout_price"] - x["base_price"]
    x["price_ratio"] = x["checkout_price"] / x["base_price"].replace(0, np.nan)
    return x

def add_history_features(frame, target="num_orders"):
    x = frame.sort_values(["center_id", "meal_id", "week"]).copy()
    g = x.groupby(["center_id", "meal_id"], sort=False)[target]
    x["lag_1"] = g.shift(1)
    x["lag_2"] = g.shift(2)
    x["lag_4"] = g.shift(4)
    x["rolling_4"] = g.transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    x["rolling_8"] = g.transform(lambda s: s.shift(1).rolling(8, min_periods=1).mean())
    x["series_mean"] = g.transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
    prev_week = x.groupby(["center_id", "meal_id"], sort=False)["week"].shift(1)
    x["week_gap"] = (x["week"] - prev_week).fillna(1)
    x[["lag_1", "lag_2", "lag_4", "rolling_4", "rolling_8", "series_mean"]] = x[
        ["lag_1", "lag_2", "lag_4", "rolling_4", "rolling_8", "series_mean"]
    ].fillna(0)
    return x

def build_model(kind='lightgbm'):
    prep = ColumnTransformer([
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True))
        ]), CAT_COLS),
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median"))
        ]), NUM_COLS)
    ], remainder="drop")
    if kind == 'random_forest':
        reg = RandomForestRegressor(
            n_estimators=24, max_depth=16, min_samples_leaf=5,
            max_features=0.85, n_jobs=4, random_state=42
        )
    else:
        reg = LGBMRegressor(
            objective='regression', n_estimators=120, learning_rate=0.05,
            num_leaves=31, max_depth=-1, min_child_samples=35,
            subsample=0.85, subsample_freq=1, colsample_bytree=0.85,
            reg_lambda=1.0, max_bin=127, n_jobs=4, importance_type='gain', random_state=42,
            verbosity=-1
        )
    return Pipeline([("preprocess", prep), ("model", reg)])

def predict_orders(model, X):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names.*", category=UserWarning)
        return np.maximum(0, np.expm1(model.predict(X)))

def metric_pack(y_true, pred):
    pred = np.maximum(0, np.asarray(pred))
    y_true = np.asarray(y_true)
    return {
        "mae": round(float(mean_absolute_error(y_true, pred)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, pred))), 3),
        "rmsle": round(float(np.sqrt(mean_squared_log_error(y_true, pred))), 4),
        "r2": round(float(r2_score(y_true, pred)), 4)
    }

def train_and_predict():
    for p in [PROCESSED, OUTPUTS, MODELS]:
        p.mkdir(parents=True, exist_ok=True)
    train, test, meals, centers = load_data()
    tr = add_history_features(enrich(train, meals, centers))
    # Rolling-origin validation: validation features use only earlier observed weeks.
    # At each weekly step, prior week's actual orders are assumed available to the operator.
    cutoff = int(tr["week"].max() - 15)
    fit = tr[(tr.week <= cutoff) & tr.lag_1.gt(0)].copy()
    valid = tr[(tr.week > cutoff) & tr.lag_1.gt(0)].copy()
    # Train on log1p(target) to reduce the influence of the highly right-skewed order counts.
    candidates = {}
    hist_fit = fit.sample(n=min(120000, len(fit)), random_state=42)
    hist_model = build_model("lightgbm")
    hist_model.fit(hist_fit[FEATURES], np.log1p(hist_fit["num_orders"]))
    candidates["lightgbm"] = (hist_model, metric_pack(valid["num_orders"], predict_orders(hist_model, valid[FEATURES])))

    # Random Forest comparison uses a deterministic training sample to keep runtime practical.
    rf_fit = fit.sample(n=min(40000, len(fit)), random_state=42)
    rf_model = build_model("random_forest")
    rf_model.fit(rf_fit[FEATURES], np.log1p(rf_fit["num_orders"]))
    candidates["random_forest"] = (rf_model, metric_pack(valid["num_orders"], predict_orders(rf_model, valid[FEATURES])))

    chosen_name = min(candidates, key=lambda name: candidates[name][1]["rmsle"])
    model, chosen_metrics = candidates[chosen_name]
    metrics = dict(chosen_metrics)
    metrics["model_comparison"] = {name: result for name, (_, result) in candidates.items()}
    metrics["selected_model"] = chosen_name
    metrics["training_sampling_note"] = "LightGBM trained on up to 120k sampled rows; Random Forest trained on up to 40k sampled rows for practical runtime."
    metrics.update({
        "validation_weeks": [int(valid.week.min()), int(valid.week.max())],
        "train_rows": int(len(fit)),
        "validation_rows": int(len(valid)),
        "cutoff_week": int(cutoff),
        "validation_strategy": "Rolling-origin one-week-ahead validation; lag features use only earlier observed weeks."
    })
    baseline = np.maximum(0, valid["lag_1"].to_numpy())
    metrics["baseline_last_week"] = metric_pack(valid["num_orders"], baseline)

    # Final fit on all historical rows with usable lag features.
    final_rows = tr[tr.lag_1.gt(0)].copy()
    sample_size = 40000 if chosen_name == "random_forest" else 120000
    final_rows = final_rows.sample(n=min(sample_size, len(final_rows)), random_state=42)
    final_model = build_model(chosen_name)
    final_model.fit(final_rows[FEATURES], np.log1p(final_rows["num_orders"]))
    joblib.dump(final_model, MODELS / "mealcast_demand_model.joblib")
    if chosen_name == "lightgbm":
        feature_names = final_model.named_steps["preprocess"].get_feature_names_out()
        importances = final_model.named_steps["model"].feature_importances_
        top_idx = np.argsort(importances)[::-1][:15]
        metrics["feature_importance"] = [
            {"feature": str(feature_names[i]), "importance": int(importances[i])}
            for i in top_idx
        ]
    baseline_metrics = metrics["baseline_last_week"]
    metrics["improvement_vs_baseline_percent"] = {
        key: round((baseline_metrics[key] - metrics[key]) / baseline_metrics[key] * 100, 2)
        for key in ["mae", "rmse", "rmsle"] if baseline_metrics[key] != 0
    }
    (MODELS / "model_config.json").write_text(json.dumps({
        "selected_model": chosen_name, "target_transform": "log1p",
        "features": FEATURES, "categorical_features": CAT_COLS, "numeric_features": NUM_COLS
    }, indent=2), encoding="utf-8")

    # Recursive 10-week prediction: predicted orders become history for subsequent weeks.
    history = {}
    for (center_id, meal_id), g in train.sort_values("week").groupby(["center_id", "meal_id"]):
        history[(int(center_id), int(meal_id))] = list(zip(g.week.astype(int), g.num_orders.astype(float)))
    test_enriched = enrich(test, meals, centers).sort_values(["week", "center_id", "meal_id"]).copy()
    predictions = []
    for week in sorted(test_enriched.week.unique()):
        week_rows = test_enriched[test_enriched.week == week].copy()
        feature_rows = []
        keys = []
        for row in week_rows.to_dict("records"):
            key = (int(row["center_id"]), int(row["meal_id"]))
            hist = history.get(key, [])
            vals = [v for _, v in hist]
            weeks = [w for w, _ in hist]
            feature_rows.append({
                **row,
                "lag_1": vals[-1] if len(vals) >= 1 else 0,
                "lag_2": vals[-2] if len(vals) >= 2 else 0,
                "lag_4": vals[-4] if len(vals) >= 4 else 0,
                "rolling_4": float(np.mean(vals[-4:])) if vals else 0,
                "rolling_8": float(np.mean(vals[-8:])) if vals else 0,
                "series_mean": float(np.mean(vals)) if vals else 0,
                "week_gap": int(week - weeks[-1]) if weeks else 1
            })
            keys.append(key)
        xf = pd.DataFrame(feature_rows)
        preds = predict_orders(final_model, xf[FEATURES])
        for (_, row), key, pred in zip(week_rows.iterrows(), keys, preds):
            predictions.append({"id": int(row.id), "week": int(row.week), "center_id": key[0],
                                "meal_id": key[1], "num_orders": int(round(float(pred)))})
            history.setdefault(key, []).append((int(week), float(pred)))
    pred_df = pd.DataFrame(predictions)
    # Preserve the exact row order of the provided test/submission template.
    pred_df = test[["id"]].merge(pred_df, on="id", how="left", validate="one_to_one")
    if pred_df["num_orders"].isna().any():
        raise RuntimeError("Some test IDs did not receive a forecast.")
    pred_df["num_orders"] = pred_df["num_orders"].astype(int)
    template = pd.read_csv(RAW / "sample_submission.csv")
    submission = template[["id"]].merge(pred_df[["id", "num_orders"]], on="id", how="left", validate="one_to_one")
    if submission["num_orders"].isna().any() or len(submission) != len(test):
        raise RuntimeError("Submission IDs do not align with sample_submission.csv.")
    submission.to_csv(OUTPUTS / "submission.csv", index=False)
    pred_df.to_csv(OUTPUTS / "forecast_detail.csv", index=False)
    with open(MODELS / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    return metrics, pred_df, tr
