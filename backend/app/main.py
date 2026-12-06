
from pathlib import Path
import json
import warnings
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT=Path(__file__).resolve().parents[2]
RAW=ROOT/"data"/"raw"
MODEL_PATH=ROOT/"models"/"mealcast_demand_model.joblib"
METRICS_PATH=ROOT/"models"/"metrics.json"
app=FastAPI(title="MealCast AI API",version="1.0.0",
            description="Weekly meal-demand forecasting and kitchen planning decision support.")
app.add_middleware(CORSMiddleware,allow_origins=["*"],allow_methods=["*"],allow_headers=["*"])
train=pd.read_csv(RAW/"train.csv")
test=pd.read_csv(RAW/"test.csv")
meals=pd.read_csv(RAW/"meal_info.csv")
centers=pd.read_csv(RAW/"fulfilment_center_info.csv")
train=train.merge(meals,on="meal_id",how="left").merge(centers,on="center_id",how="left")
model=joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
metrics=json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else None

class ForecastRequest(BaseModel):
    center_id:int
    meal_id:int
    week:int=Field(ge=146,le=155)
    checkout_price:float=Field(gt=0)
    base_price:float=Field(gt=0)
    emailer_for_promotion:int=Field(default=0,ge=0,le=1)
    homepage_featured:int=Field(default=0,ge=0,le=1)

def get_history(center_id,meal_id):
    return train[(train.center_id==center_id)&(train.meal_id==meal_id)].sort_values("week")

@app.get("/api/health")
def health():
    return {"status":"ok","project":"MealCast AI","model_loaded":model is not None,
            "train_rows":len(train),"test_rows":len(test)}

@app.get("/api/overview")
def overview():
    weekly=train.groupby("week",as_index=False).num_orders.sum()
    category=train.groupby("category",as_index=False).num_orders.sum().sort_values("num_orders",ascending=False)
    return {"kpis":{"train_rows":len(train),"test_rows":len(test),"centers":int(train.center_id.nunique()),
                    "meals":int(train.meal_id.nunique()),"weeks":int(train.week.nunique()),
                    "total_orders":int(train.num_orders.sum()),"avg_orders":round(float(train.num_orders.mean()),2)},
            "weekly":[{"week":int(r.week),"orders":int(r.num_orders)} for r in weekly.itertuples()],
            "categories":[{"category":r.category,"orders":int(r.num_orders)} for r in category.itertuples()],
            "metrics":metrics}

@app.get("/api/items")
def items():
    return meals.sort_values(["category","meal_id"]).to_dict(orient="records")

@app.get("/api/centers")
def centers_list():
    return centers.drop_duplicates("center_id").sort_values("center_id").to_dict(orient="records")

@app.get("/api/analytics")
def analytics():
    by_center=train.groupby(["center_id","center_type"],as_index=False).num_orders.sum().sort_values("num_orders",ascending=False).head(15)
    by_category=train.groupby(["category","cuisine"],as_index=False).num_orders.sum().sort_values("num_orders",ascending=False)
    by_week=train.groupby("week",as_index=False).num_orders.agg(["sum","mean"]).reset_index()
    return {"centers":[{"center_id":int(r.center_id),"center_type":r.center_type,"orders":int(r.num_orders)} for r in by_center.itertuples()],
            "categories":[{"category":r.category,"cuisine":r.cuisine,"orders":int(r.num_orders)} for r in by_category.itertuples()],
            "weekly":[{"week":int(r.week),"orders":int(r.sum),"avg_orders":round(float(r.mean),2)} for r in by_week.itertuples()]}

@app.get("/api/model")
def model_info():
    if not metrics: raise HTTPException(503,"Model has not been trained. Run python -m ml.train from project root.")
    return metrics

@app.post("/api/forecast")
def forecast(req:ForecastRequest):
    if model is None: raise HTTPException(503,"Model artifact missing. Run python -m ml.train from project root.")
    hist=get_history(req.center_id,req.meal_id)
    if hist.empty: raise HTTPException(404,"No historical series for this center and meal combination.")
    vals=hist.num_orders.astype(float).tolist()
    weeks=hist.week.astype(int).tolist()
    row=meals[meals.meal_id==req.meal_id]
    center=centers[centers.center_id==req.center_id]
    if row.empty or center.empty: raise HTTPException(404,"Unknown meal_id or center_id.")
    meal=row.iloc[0]; c=center.iloc[0]
    prediction_rows=[]
    for w in range(146,req.week+1):
        if w==req.week:
            checkout=req.checkout_price; base=req.base_price
            email=req.emailer_for_promotion; featured=req.homepage_featured
        else:
            trow=test[(test.center_id==req.center_id)&(test.meal_id==req.meal_id)&(test.week==w)]
            if trow.empty: continue
            trow=trow.iloc[0]; checkout=float(trow.checkout_price); base=float(trow.base_price)
            email=int(trow.emailer_for_promotion); featured=int(trow.homepage_featured)
        feat={
            "center_id":req.center_id,"meal_id":req.meal_id,"city_code":c.city_code,"region_code":c.region_code,
            "center_type":c.center_type,"category":meal.category,"cuisine":meal.cuisine,
            "week":w,"checkout_price":checkout,"base_price":base,"price_diff":checkout-base,
            "price_ratio":checkout/base if base else 1,"emailer_for_promotion":email,
            "homepage_featured":featured,"op_area":c.op_area,
            "lag_1":vals[-1] if vals else 0,"lag_2":vals[-2] if len(vals)>1 else 0,
            "lag_4":vals[-4] if len(vals)>3 else 0,"rolling_4":float(np.mean(vals[-4:])) if vals else 0,
            "rolling_8":float(np.mean(vals[-8:])) if vals else 0,"series_mean":float(np.mean(vals)) if vals else 0,
            "week_gap":w-weeks[-1] if weeks else 1}
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names.*", category=UserWarning)
            p=max(0,float(np.expm1(model.predict(pd.DataFrame([feat]))[0])))
        vals.append(p); weeks.append(w)
        prediction_rows.append({"week":w,"predicted_orders":int(round(p))})
    result=prediction_rows[-1]
    history_mean=float(hist.num_orders.mean())
    change_pct=((float(result["predicted_orders"])-history_mean)/history_mean*100) if history_mean else 0.0
    if change_pct >= 10:
        signal="Demand is materially above this series' historical average. Review capacity, staffing and ingredient availability."
    elif change_pct <= -10:
        signal="Demand is materially below this series' historical average. Review preparation and procurement plans before committing stock."
    else:
        signal="Forecast is close to the historical average. Use the forecast as one input alongside current operational information."
    return {"center_id":req.center_id,"meal_id":req.meal_id,"category":meal.category,"cuisine":meal.cuisine,
            **result,"forecast_path":prediction_rows,
            "history_last_week":int(hist.week.max()),"history_mean":round(history_mean,2),
            "change_vs_history_pct":round(change_pct,2),"decision_signal":signal,
            "forecast_horizon":req.week-145,"method":"Recursive multi-step forecasting",
            "note":"This predicts orders, not kilograms or portions of food waste. Convert demand to procurement/production plans only with operational yield and portion-size data."}

@app.get("/api/predictions")
def predictions():
    path=ROOT/"data"/"outputs"/"forecast_detail.csv"
    if not path.exists(): raise HTTPException(404,"Forecast output not found. Run python -m ml.train.")
    df=pd.read_csv(path)
    return {"rows":len(df),"predictions":df.head(500).to_dict(orient="records")}


@app.get("/api/submission/download")
def download_submission():
    path=ROOT/"data"/"outputs"/"submission.csv"
    if not path.exists():
        raise HTTPException(404,"Submission file not found. Run python -m ml.train first.")
    return FileResponse(path, media_type="text/csv", filename="MealCast_AI_submission.csv")
