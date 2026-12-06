
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def test_raw_dataset_dimensions():
    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    meals = pd.read_csv(ROOT / "data/raw/meal_info.csv")
    centers = pd.read_csv(ROOT / "data/raw/fulfilment_center_info.csv")
    assert train.shape == (456548, 9)
    assert test.shape == (32573, 8)
    assert meals.meal_id.nunique() == 51
    assert centers.center_id.nunique() == 77

def test_submission_contract():
    template = pd.read_csv(ROOT / "data/raw/sample_submission.csv")
    output = pd.read_csv(ROOT / "data/outputs/submission.csv")
    assert list(output.columns) == ["id", "num_orders"]
    assert len(output) == len(template)
    assert output.id.equals(template.id)
    assert output.id.is_unique
    assert output.num_orders.notna().all()
    assert (output.num_orders >= 0).all()
