"""M5 loader on a tiny synthetic file set in the official M5 layout."""
import numpy as np
import pandas as pd
import pytest

from rdf.dataset import supervised_table
from rdf.m5 import audit_m5, load_m5_matrices


@pytest.fixture()
def m5(tmp_path):
    n = 140
    dates = pd.date_range("2011-01-29", periods=n, freq="D")
    wk = 11101 + np.arange(n) // 7
    cal = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "wm_yr_wk": wk, "weekday": dates.day_name(),
                        "wday": dates.dayofweek, "month": dates.month, "year": dates.year,
                        "d": [f"d_{i + 1}" for i in range(n)], "event_name_1": [None] * n, "event_type_1": [None] * n,
                        "event_name_2": [None] * n, "event_type_2": [None] * n,
                        "snap_CA": (dates.day < 11).astype(int), "snap_TX": 0, "snap_WI": 0})
    cal.loc[10, "event_name_1"] = "SuperBowl"
    cal.to_csv(tmp_path / "calendar.csv", index=False)
    rng = np.random.default_rng(0)
    rows, prices = [], []
    for st in ("CA_1", "CA_2"):
        for it in ("FOODS_1_001", "FOODS_1_002", "HOBBIES_1_001"):
            dept = it.rsplit("_", 1)[0]
            r = {"id": f"{it}_{st}_evaluation", "item_id": it, "dept_id": dept, "cat_id": dept.split("_")[0],
                 "store_id": st, "state_id": "CA"}
            y = rng.poisson(3, n)
            if it == "FOODS_1_002":
                y[:30] = 0  # not yet listed
            r.update({f"d_{i + 1}": int(v) for i, v in enumerate(y)})
            rows.append(r)
            for w in np.unique(wk):
                if it == "FOODS_1_002" and w < wk[30]:
                    continue
                prices.append({"store_id": st, "item_id": it, "wm_yr_wk": w, "sell_price": 2.5})
    pd.DataFrame(rows).to_csv(tmp_path / "sales_train_evaluation.csv", index=False)
    pd.DataFrame(prices).to_csv(tmp_path / "sell_prices.csv", index=False)
    return tmp_path


def test_audit(m5):
    rep = audit_m5(m5)
    assert rep["sales_train_evaluation.csv"]["n_series"] == 6
    assert rep["sales_train_evaluation.csv"]["last_day"] == "d_140"


def test_store_dept_aggregation(m5):
    m = load_m5_matrices(m5, "store_dept")
    raw = pd.read_csv(m5 / "sales_train_evaluation.csv")
    d = [c for c in raw.columns if c.startswith("d_")]
    exp = raw[(raw.store_id == "CA_1") & (raw.dept_id == "FOODS_1")][d].sum().to_numpy()
    i = list(m["series_ids"]).index("CA_1|FOODS_1")
    assert np.allclose(m["Y"][i], exp)
    assert m["Y"].shape == (4, 140)  # 2 stores x 2 departments
    assert m["known"]["snap"][i, 5] == 1 and m["known"]["event"][i, 10] == 1


def test_item_level_listing_and_features(m5):
    m = load_m5_matrices(m5, "item_store", store="CA_1")
    i = [k for k, s in enumerate(m["series_ids"]) if "FOODS_1_002" in s][0]
    assert m["known"]["listed"][i, :28].sum() == 0 and m["known"]["listed"][i, 28:].all()  # weekly prices: listed from the week containing day 30
    X = supervised_table(m, [m["dates"][80]], range(1, 29))
    assert set(X.horizon) == set(range(1, 29)) and not X[["log_price", "snap", "event"]].isna().any().any()
