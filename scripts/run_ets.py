"""ETS baseline (Holt-Winters exponential smoothing) on the same 4 rolling-origin folds as E1/E2.

Per series and per fold, fitted on log1p(sales) over the 364 days ending at the
fold origin, weekly additive seasonality (m = 7):
    ets_ANA   : ETS(A,N,A)  level + seasonal, no trend
    ets_AAdA  : ETS(A,Ad,A) damped additive trend
Forecasts are back-transformed with expm1 and clipped at 0. Series whose
364-day window is all zero get a zero forecast (ETS is undefined there).
Series whose fit fails fall back to seasonal MA (4 weeks); the count is logged.

Outputs: data/processed/ets_forecasts.parquet, reports/ets_*.csv, reports/runs/ets.json
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from statsmodels.tsa.holtwinters import ExponentialSmoothing  # noqa: E402

from rdf.data import load_panel  # noqa: E402
from rdf.evaluate import score_by  # noqa: E402
from rdf.validation import rolling_origin_folds  # noqa: E402

H, WIN = 16, 364


def fit_one(y: np.ndarray, spec: str) -> tuple[np.ndarray, str]:
    """Return (16-step forecast, status)."""
    if y.sum() == 0:
        return np.zeros(H), "all_zero"
    z = np.log1p(y)
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            if spec == "ets_ANA":
                m = ExponentialSmoothing(z, trend=None, seasonal="add", seasonal_periods=7).fit()
            else:
                m = ExponentialSmoothing(z, trend="add", damped_trend=True, seasonal="add",
                                         seasonal_periods=7).fit()
        f = np.clip(np.expm1(m.forecast(H)), 0, None)
        if not np.isfinite(f).all():
            raise FloatingPointError("non-finite forecast")
        status = "converged" if not any("Convergence" in str(x.message) for x in w) else "convergence_warning"
        return f, status
    except Exception as e:  # noqa: BLE001 - every failure is logged and counted below
        fb = np.array([y[-28:].reshape(4, 7)[:, (h - 1) % 7].mean() for h in range(1, H + 1)])
        return fb, f"failed:{type(e).__name__}"


def main() -> None:
    t0 = time.time()
    panel = load_panel(ROOT / "data/raw/favorita")
    W = panel.pivot(index="series_id", columns="date", values="y")
    folds = rolling_origin_folds("2017-07-30", 4, H)
    rows, status = [], []
    for f in folds:
        hist = W.loc[:, :f.train_end].iloc[:, -WIN:].to_numpy()
        fut = pd.date_range(f.val_start, f.val_end, freq="D")
        for spec in ("ets_ANA", "ets_AAdA"):
            out = Parallel(n_jobs=2, batch_size=32)(delayed(fit_one)(hist[i], spec) for i in range(len(W)))
            for sid, (fc, st) in zip(W.index, out):
                rows.append(pd.DataFrame({"series_id": sid, "date": fut, "horizon": np.arange(1, H + 1),
                                          "fold": f.fold, "model": spec, "yhat": fc,
                                          "y": W.loc[sid, fut].to_numpy()}))
                status.append({"fold": f.fold, "model": spec, "series_id": sid, "status": st})
            print(f.fold, spec, round(time.time() - t0), "s", flush=True)
    res = pd.concat(rows, ignore_index=True)
    res.to_parquet(ROOT / "data/processed/ets_forecasts.parquet", index=False)
    st = pd.DataFrame(status)
    st.groupby(["model", "status"]).size().rename("n").reset_index().to_csv(ROOT / "reports/ets_fit_status.csv", index=False)
    pf = pd.concat([score_by(g, "fold").assign(model=m) for m, g in res.groupby("model")])
    pf.to_csv(ROOT / "reports/ets_per_fold.csv", index=False)
    pd.concat([score_by(g, "horizon").assign(model=m) for m, g in res.groupby("model")]).to_csv(
        ROOT / "reports/ets_by_horizon.csv", index=False)
    (ROOT / "reports/runs/ets.json").write_text(json.dumps(
        {"window_days": WIN, "seasonal_periods": 7, "transform": "log1p", "runtime_s": round(time.time() - t0)}, indent=2))
    print(pf.groupby("model")[["WAPE", "RMSLE"]].agg(["mean", "std"]).round(4))
    print(st.groupby(["model", "status"]).size())


if __name__ == "__main__":
    main()
