
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/"data"/"raw"
OUT=ROOT/"reports"/"figures"
OUT.mkdir(parents=True,exist_ok=True)
train=pd.read_csv(RAW/"train.csv")
test=pd.read_csv(RAW/"test.csv")
meals=pd.read_csv(RAW/"meal_info.csv")
centers=pd.read_csv(RAW/"fulfilment_center_info.csv")
summary={
 "train_shape":list(train.shape),"test_shape":list(test.shape),
 "meal_count":int(meals.meal_id.nunique()),"center_count":int(centers.center_id.nunique()),
 "week_range":[int(train.week.min()),int(train.week.max())],
 "target":{"mean":round(float(train.num_orders.mean()),2),"median":float(train.num_orders.median()),
           "std":round(float(train.num_orders.std()),2),"min":int(train.num_orders.min()),"max":int(train.num_orders.max())},
 "missing_values":{k:int(v) for k,v in train.isna().sum().items()},
 "duplicate_rows":int(train.duplicated().sum()),
 "unique_center_meal_series":int(train[["center_id","meal_id"]].drop_duplicates().shape[0]),
 "test_week_range":[int(test.week.min()),int(test.week.max())]
}
weekly=train.groupby("week",as_index=False).num_orders.agg(["sum","mean"]).reset_index()
plt.figure(figsize=(11,5)); plt.plot(weekly["week"],weekly["sum"]); plt.xlabel("Week"); plt.ylabel("Total orders"); plt.title("Weekly total orders"); plt.tight_layout(); plt.savefig(OUT/"weekly_orders.png",dpi=160); plt.close()
cat=train.merge(meals,on="meal_id").groupby("category").num_orders.sum().sort_values(ascending=False)
plt.figure(figsize=(10,5)); cat.plot(kind="bar"); plt.ylabel("Total orders"); plt.title("Orders by meal category"); plt.tight_layout(); plt.savefig(OUT/"orders_by_category.png",dpi=160); plt.close()
center=train.groupby("center_id").num_orders.sum().sort_values(ascending=False).head(15)
plt.figure(figsize=(10,5)); center.plot(kind="bar"); plt.ylabel("Total orders"); plt.title("Top 15 centers by orders"); plt.tight_layout(); plt.savefig(OUT/"top_centers.png",dpi=160); plt.close()
with open(ROOT/"reports"/"eda_summary.json","w",encoding="utf-8") as f: json.dump(summary,f,ensure_ascii=False,indent=2)
print(json.dumps(summary,ensure_ascii=False,indent=2))
