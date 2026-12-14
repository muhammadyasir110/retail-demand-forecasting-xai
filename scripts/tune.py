"""Hyperparameter selection on folds 1-3 only (fold 4 is a selection check,
the final test is never touched). Writes reports/tuning.csv and configs/selected.json."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from rdf import metrics as M  # noqa: E402
from rdf.models import XGB, RidgeModel, feature_columns, prepare  # noqa: E402
from rdf.validation import rolling_origin_folds  # noqa: E402

D = pd.read_parquet(ROOT / "data/processed/supervised_dev.parquet")
cols = feature_columns(D)
folds = rolling_origin_folds("2017-07-30", 4, 16)[:3]

grid = {
    "xgb_d6_lr08": lambda: XGB(max_depth=6, learning_rate=0.08, n_estimators=400),
    "xgb_d8_lr05": lambda: XGB(max_depth=8, learning_rate=0.05, n_estimators=400),
    "xgb_d10_lr05_mcw50": lambda: XGB(max_depth=10, learning_rate=0.05, n_estimators=400, min_child_weight=50),
    "ridge_a0.1": lambda: RidgeModel(alpha=0.1),
    "ridge_a10": lambda: RidgeModel(alpha=10.0),
}
rows = []
for f in folds:
    tr = D[D.target_date <= f.train_end]
    va = D[D.origin == f.train_end]
    Xtr, Xva = prepare(tr, cols), prepare(va, cols)
    for name, mk in grid.items():
        t = time.time()
        p = mk().fit(Xtr, tr.y.to_numpy()).predict(Xva)
        rows.append({"config": name, "fold": f.fold, "WAPE": M.wape(va.y, p),
                     "RMSLE": M.rmsle(va.y, p), "fit_s": round(time.time() - t, 1)})
        print(rows[-1], flush=True)
res = pd.DataFrame(rows)
res.to_csv(ROOT / "reports/tuning.csv", index=False)
summ = res.groupby("config")[["WAPE", "RMSLE"]].mean().sort_values("WAPE")
print(summ)
best_xgb = summ[summ.index.str.startswith("xgb")].index[0]
best_ridge = summ[summ.index.str.startswith("ridge")].index[0]
(ROOT / "configs").mkdir(exist_ok=True)
(ROOT / "configs/selected.json").write_text(json.dumps(
    {"xgb": best_xgb, "ridge": best_ridge, "selected_on": "mean WAPE over folds 1-3"}, indent=2))
