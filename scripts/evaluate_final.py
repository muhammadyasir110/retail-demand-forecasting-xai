"""The ONE evaluation on the untouched final test window (2017-07-31..2017-08-15).

All choices (features, models, hyperparameters, baselines) were frozen on the
development folds before this script was run. Models are refit on all targets
<= 2017-07-30 and forecast h = 1..16 from origin 2017-07-30.
Writes reports/final_test.csv, reports/final_test_by_horizon.csv, reports/final_test_meta.json.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rdf import metrics as M  # noqa: E402
from rdf.baselines import BASELINES  # noqa: E402
from rdf.data import load_panel  # noqa: E402
from rdf.dataset import favorita_matrices, supervised_table  # noqa: E402
from rdf.evaluate import join_actuals, score, score_by  # noqa: E402
from rdf.models import RF, XGB, RidgeModel, feature_columns, prepare  # noqa: E402

LOCK = ROOT / "reports/final_test_meta.json"
if LOCK.exists():
    sys.exit("final test already evaluated once; refusing to re-run (delete the lock only with a logged reason)")

ORIGIN = pd.Timestamp("2017-07-30")
m = favorita_matrices(ROOT / "data/raw/favorita")
dev = pd.read_parquet(ROOT / "data/processed/supervised_dev.parquet")
cols = feature_columns(dev)
Xte = supervised_table(m, [ORIGIN], range(1, 17))
assert Xte.target_date.min() == pd.Timestamp("2017-07-31") and Xte.target_date.max() == pd.Timestamp("2017-08-15")
Xtr = prepare(dev, cols)
ytr = dev.y.to_numpy()
Xt = prepare(Xte, cols)

CFG = dict(max_depth=8, learning_rate=0.05, n_estimators=400)
preds = {
    "xgboost": XGB(seed=0, **CFG).fit(Xtr, ytr).predict(Xt),
    "random_forest": RF(seed=0).fit(Xtr, ytr).predict(Xt),
    "ridge": RidgeModel(alpha=0.1, seed=0).fit(Xtr, ytr).predict(Xt),
}
q = {t: XGB(seed=0, quantile_alpha=t, **CFG).fit(Xtr, ytr).predict(Xt) for t in (0.1, 0.9)}
seeds = [XGB(seed=s, **CFG).fit(Xtr, ytr).predict(Xt) for s in (1, 2)]

rows = []
base = pd.DataFrame({"series_id": Xte.series_id, "date": Xte.target_date, "horizon": Xte.horizon, "y": Xte.y})
for name, p in preds.items():
    rows.append(base.assign(model=name, yhat=p))
panel = load_panel(ROOT / "data/raw/favorita")
for name, fn in BASELINES.items():
    fc = join_actuals(fn(panel[panel.date <= ORIGIN], ORIGIN, 16), panel)
    rows.append(fc.assign(model=name)[["series_id", "date", "horizon", "y", "model", "yhat"]])
allp = pd.concat(rows, ignore_index=True)
overall = pd.DataFrame([{"model": mname, **score(g)} for mname, g in allp.groupby("model")]).sort_values("WAPE")
overall.to_csv(ROOT / "reports/final_test.csv", index=False)
pd.concat([score_by(g, "horizon").assign(model=mn) for mn, g in allp.groupby("model")]).to_csv(
    ROOT / "reports/final_test_by_horizon.csv", index=False)
lo, hi = np.minimum(q[0.1], q[0.9]), np.maximum(q[0.1], q[0.9])
meta = {
    "evaluated_at": datetime.now().isoformat(timespec="seconds"),
    "origin": str(ORIGIN.date()), "test_window": ["2017-07-31", "2017-08-15"],
    "n_cells": int(len(Xte)),
    "xgb_quantile": {"coverage80": M.coverage(Xte.y, lo, hi), "width80": M.interval_width(lo, hi),
                     "pinball10": M.pinball(Xte.y, lo, 0.1), "pinball90": M.pinball(Xte.y, hi, 0.9)},
    "xgb_seed_sensitivity_WAPE": [M.wape(Xte.y, preds["xgboost"])] + [M.wape(Xte.y, s) for s in seeds],
}
LOCK.write_text(json.dumps(meta, indent=2))
allp.to_parquet(ROOT / "data/processed/final_test_forecasts.parquet", index=False)
print(overall.round(4).to_string(index=False))
print(json.dumps(meta, indent=2))
