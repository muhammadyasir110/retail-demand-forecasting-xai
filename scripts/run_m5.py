"""M5 secondary benchmark (subset replication, NOT the official M5 protocol).

Usage: python scripts/run_m5.py --level store_dept|item_store [--final]

Protocol (fixed before running, mirrors the Favorita study):
  horizon 28 days (M5 horizon); development ends d_1913 (2016-04-24);
  4 rolling-origin folds of 28 days inside development; final test d_1914..d_1941
  (2016-04-25..2016-05-22) evaluated ONCE with --final (locked afterwards).
  Models: seasonal naive (7), moving average (28), seasonal MA (4 weeks), XGBoost with the
  configuration selected on Favorita (no M5 tuning: a transfer test).
  Training origins: every 3 days (store_dept) or 9 days (item_store, compute limit) so all
  weekdays appear as origins; targets <= fold origin.
Metrics: WAPE, MAE, RMSE, RMSLE and the UNWEIGHTED mean RMSSE (M5-style scaling by the in-sample
one-step naive MSE from each series' first non-zero sale). The official M5 metric is the weighted
WRMSSE over 12 aggregation levels; it is not reproduced here.
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rdf.baselines import moving_average, seasonal_moving_average, seasonal_naive  # noqa: E402
from rdf.dataset import supervised_table  # noqa: E402
from rdf.evaluate import score, score_by  # noqa: E402
from rdf.m5 import audit_m5, load_m5_matrices  # noqa: E402
from rdf.models import XGB, feature_columns, prepare  # noqa: E402
from rdf.validation import rolling_origin_folds  # noqa: E402

H = 28
CFG = dict(max_depth=8, learning_rate=0.05, n_estimators=400)


def rmsse_per_series(Y, dates, df):
    """Unweighted RMSSE per series: sqrt(mean_h (y-yhat)^2 / scale), scale from history <= origin."""
    out = []
    for (sid, origin, model), g in df.groupby(["series_id", "origin", "model"]):
        i = int(np.where(SID == sid)[0][0])
        o = dates.get_loc(origin)
        h = Y[i, : o + 1]
        nz = np.nonzero(h)[0]
        if len(nz) < 2:
            continue
        h = h[nz[0]:]
        scale = np.mean(np.diff(h) ** 2)
        if scale <= 0:
            continue
        out.append({"series_id": sid, "origin": origin, "model": model,
                    "RMSSE": float(np.sqrt(np.mean((g.y - g.yhat.clip(lower=0)) ** 2) / scale))})
    return pd.DataFrame(out)


def forecasts_for_origin(m, panel, origin, train_rows, cols):
    rows = []
    for name, fn in (("seasonal_naive_7", lambda p, o: seasonal_naive(p, o, H, 7)),
                     ("moving_average_28", lambda p, o: moving_average(p, o, H, 28)),
                     ("seasonal_ma_4w", lambda p, o: seasonal_moving_average(p, o, H, 4, 7))):
        fc = fn(panel[panel.date <= origin], origin)
        fc = fc.merge(panel[["series_id", "date", "y"]], on=["series_id", "date"])
        rows.append(fc.assign(model=name))
    va = supervised_table(m, [origin], range(1, H + 1))
    p = XGB(seed=0, **CFG).fit(prepare(train_rows, cols), train_rows.y.to_numpy()).predict(prepare(va, cols))
    rows.append(pd.DataFrame({"series_id": va.series_id.to_numpy(), "date": va.target_date.to_numpy(),
                              "horizon": va.horizon.to_numpy(), "yhat": p, "y": va.y.to_numpy(), "model": "xgboost"}))
    out = pd.concat(rows, ignore_index=True)
    out["origin"] = origin
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--level", default="store_dept", choices=["store_dept", "item_store"])
ap.add_argument("--final", action="store_true")
ap.add_argument("--raw", default=str(ROOT / "data/raw/m5"))
a = ap.parse_args()
t0 = time.time()
R = ROOT / "reports"
(R / "runs").mkdir(parents=True, exist_ok=True)
audit = audit_m5(a.raw)
(R / "m5_data_audit.json").write_text(json.dumps(audit, indent=2))
m = load_m5_matrices(a.raw, a.level)
SID = m["series_ids"]
dates = m["dates"]
dev_end = dates[m["d_cols"].index("d_1913")]
panel = pd.DataFrame({"series_id": np.repeat(SID, len(dates)), "date": np.tile(dates, len(SID)), "y": m["Y"].ravel()})
stride = "3D" if a.level == "store_dept" else "9D"
start = "2012-06-01" if a.level == "store_dept" else "2014-06-01"
allo = pd.date_range(start, dev_end, freq=stride)
T = supervised_table(m, allo, range(1, H + 1))
cols = feature_columns(T)
print("table", T.shape, round(time.time() - t0), flush=True)

if not a.final:
    res = []
    for f in rolling_origin_folds(dev_end, 4, H):
        tr = T[T.target_date <= f.train_end]
        res.append(forecasts_for_origin(m, panel, f.train_end, tr, cols).assign(fold=f.fold))
        print("fold", f.fold, round(time.time() - t0), flush=True)
    res = pd.concat(res, ignore_index=True)
    res.to_parquet(ROOT / f"data/processed/m5_{a.level}_backtest.parquet", index=False)
    pf = pd.concat([score_by(g, "fold").assign(model=k) for k, g in res.groupby("model")])
    rs = rmsse_per_series(m["Y"], dates, res).merge(res[["origin", "fold"]].drop_duplicates(), on="origin")
    pf = pf.merge(rs.groupby(["model", "fold"]).RMSSE.mean().rename("RMSSE_unweighted").reset_index(), on=["model", "fold"])
    pf.to_csv(R / f"m5_{a.level}_per_fold.csv", index=False)
    pd.concat([score_by(g, "horizon").assign(model=k) for k, g in res.groupby("model")]).to_csv(
        R / f"m5_{a.level}_by_horizon.csv", index=False)
    print(pf.groupby("model")[["WAPE", "RMSLE", "RMSSE_unweighted"]].agg(["mean", "std"]).round(4))
else:
    lock = R / f"m5_{a.level}_final_meta.json"
    if lock.exists():
        sys.exit("M5 final test already evaluated once for this level; refusing to re-run")
    res = forecasts_for_origin(m, panel, dev_end, T, cols)
    assert res.date.min() == dates[m["d_cols"].index("d_1914")] and res.date.max() == dates[-1]
    rs = rmsse_per_series(m["Y"], dates, res)
    tab = pd.DataFrame([{"model": k, **score(g)} for k, g in res.groupby("model")]).merge(
        rs.groupby("model").RMSSE.mean().rename("RMSSE_unweighted").reset_index(), on="model").sort_values("WAPE")
    tab.to_csv(R / f"m5_{a.level}_final_test.csv", index=False)
    lock.write_text(json.dumps({"evaluated_at": datetime.now().isoformat(timespec="seconds"), "level": a.level,
                                "test_days": ["d_1914", "d_1941"], "n_series": int(len(SID)), "config": CFG}, indent=2))
    print(tab.round(4).to_string())
(R / f"runs/m5_{a.level}{'_final' if a.final else ''}.json").write_text(json.dumps(
    {"level": a.level, "n_series": int(len(SID)), "train_origin_stride": stride, "train_rows": int(len(T)),
     "features": cols, "runtime_s": round(time.time() - t0)}, indent=2))
