"""Produce the forecast input for the inventory project (FORECAST_INTERFACE v1).

A single XGBoost point model is frozen at 2016-12-31 (targets <= that date) and
then issues forecasts at EVERY daily origin from 2016-12-31 to 2017-07-29 for
h = 1..7. No refitting inside the window, so no information after an origin is
used. The final test window of this project (2017-07-31..08-15) is not used.

Output: data/processed/inventory_forecasts.npz with
    series_ids [S], dates [T] (origin dates), actual [S, T+7] daily sales for
    dates[0]..dates[-1]+7, F_xgb [S, T, 7], F_sma [S, T, 7] (seasonal MA 4w),
    hist_actual [S, 184] daily sales 2016-07-01..2016-12-31 (for static policies).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rdf.dataset import favorita_matrices, supervised_table  # noqa: E402
from rdf.models import XGB, feature_columns, prepare  # noqa: E402

t0 = time.time()
FREEZE = pd.Timestamp("2016-12-31")
H = 7
m = favorita_matrices(ROOT / "data/raw/favorita")
sel = json.loads((ROOT / "configs/selected.json").read_text())
assert sel["xgb"] == "xgb_d8_lr05"

train_origins = pd.date_range("2015-08-01", FREEZE - pd.Timedelta(days=1), freq="7D")
T = supervised_table(m, train_origins, range(1, 17))
T = T[T.target_date <= FREEZE]
cols = feature_columns(T)
model = XGB(max_depth=8, learning_rate=0.05, n_estimators=400, seed=0).fit(prepare(T, cols), T.y.to_numpy())
print("fit done", round(time.time() - t0), "s, rows", len(T), flush=True)
del T

origins = pd.date_range(FREEZE, "2017-07-29", freq="D")
S = len(m["series_ids"])
F = np.zeros((S, len(origins), H), dtype=np.float32)
for chunk in np.array_split(np.arange(len(origins)), 8):
    X = supervised_table(m, origins[chunk], range(1, H + 1))
    p = model.predict(prepare(X, cols))
    oi = origins.get_indexer(X.origin)
    F[X.row.to_numpy(), oi, X.horizon.to_numpy() - 1] = p
print("forecasts done", round(time.time() - t0), "s", flush=True)

Y, dates = m["Y"], m["dates"]
o_idx = dates.get_indexer(origins)
# seasonal MA (4 weeks) forecast at each origin: mean of same weekday over last 4 weeks
F_sma = np.zeros_like(F)
for j, o in enumerate(o_idx):
    for h in range(1, H + 1):
        t = o + h
        # h <= 7 implies t - 7k <= o for k >= 1, so all four values are already observed at o
        F_sma[:, j, h - 1] = np.mean([Y[:, t - 7 * k] for k in range(1, 5)], axis=0)
actual = Y[:, o_idx[0] : o_idx[-1] + H + 1]
h0, h1 = dates.get_loc(pd.Timestamp("2016-07-01")), dates.get_loc(FREEZE)
np.savez_compressed(
    ROOT / "data/processed/inventory_forecasts.npz",
    series_ids=np.asarray(m["series_ids"], dtype=str), dates=np.asarray(origins.strftime("%Y-%m-%d"), dtype=str), actual=actual,
    F_xgb=F, F_sma=F_sma, hist_actual=Y[:, h0 : h1 + 1],
    meta=json.dumps({"interface": "v1", "freeze": str(FREEZE.date()), "horizons": H,
                     "model": "xgb_d8_lr05 seed 0", "runtime_s": round(time.time() - t0)}),
)
print("saved", actual.shape, F.shape, round(time.time() - t0), "s")
