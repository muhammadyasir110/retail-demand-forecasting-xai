"""E2 (+E6 segments): Ridge, Random Forest, XGBoost under the 4-fold rolling-origin backtest,
compared with E1 baselines on identical (series, date) cells.

Outputs: data/processed/e2_forecasts.parquet, reports/e2_*.csv, MLflow runs ('rdf-e2').
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rdf.demand_class import adi_cv2, classify  # noqa: E402
from rdf.evaluate import score_by  # noqa: E402
from rdf.models import RF, XGB, RidgeModel, feature_columns, prepare  # noqa: E402
from rdf.validation import rolling_origin_folds  # noqa: E402

SEED = 0
sel = json.loads((ROOT / "configs/selected.json").read_text())
XGB_CFG = {
    "xgb_d6_lr08": dict(max_depth=6, learning_rate=0.08, n_estimators=400),
    "xgb_d8_lr05": dict(max_depth=8, learning_rate=0.05, n_estimators=400),
    "xgb_d10_lr05_mcw50": dict(max_depth=10, learning_rate=0.05, n_estimators=400, min_child_weight=50),
}[sel["xgb"]]
RIDGE_A = float(sel["ridge"].split("_a")[1])

D = pd.read_parquet(ROOT / "data/processed/supervised_dev.parquet")
cols = feature_columns(D)
folds = rolling_origin_folds("2017-07-30", 4, 16)
models = {
    "ridge": lambda: RidgeModel(alpha=RIDGE_A, seed=SEED),
    "random_forest": lambda: RF(seed=SEED),
    "xgboost": lambda: XGB(seed=SEED, **XGB_CFG),
}

out, timing = [], []
for f in folds:
    tr = D[D.target_date <= f.train_end]
    va = D[D.origin == f.train_end]
    Xtr, Xva = prepare(tr, cols), prepare(va, cols)
    for name, mk in models.items():
        t = time.time()
        p = mk().fit(Xtr, tr.y.to_numpy()).predict(Xva)
        timing.append({"model": name, "fold": f.fold, "fit_predict_s": round(time.time() - t, 1)})
        print(timing[-1], flush=True)
        out.append(pd.DataFrame({"series_id": va.series_id.to_numpy(), "date": va.target_date.to_numpy(),
                                 "horizon": va.horizon.to_numpy(), "fold": f.fold, "model": name,
                                 "yhat": p, "y": va.y.to_numpy()}))
ml = pd.concat(out, ignore_index=True)
base = pd.read_parquet(ROOT / "data/processed/e1_baseline_forecasts.parquet")
allf = pd.concat([ml, base[ml.columns]], ignore_index=True)
allf.to_parquet(ROOT / "data/processed/e2_forecasts.parquet", index=False)

# segments: demand class from the 365 days before the first fold origin (past-only)
Y = pd.read_parquet(ROOT / "data/processed/supervised_dev.parquet", columns=["series_id"]).series_id.unique()
panel_hist = D[(D.horizon == 1)][["series_id", "origin", "lag_0"]]
hist = panel_hist[(panel_hist.origin <= folds[0].train_end) & (panel_hist.origin > folds[0].train_end - pd.Timedelta(days=365))]
cls = hist.groupby("series_id")["lag_0"].apply(lambda s: classify(*adi_cv2(s.to_numpy()))).rename("demand_class")
meta = pd.read_csv(ROOT / "data/raw/favorita/stores.csv")[["store_nbr", "type"]].rename(columns={"type": "store_type"})
allf = allf.merge(cls, left_on="series_id", right_index=True, how="left")
allf["store_nbr"] = allf.series_id.str.split("|").str[0].astype(int)
allf["family"] = allf.series_id.str.split("|", n=1).str[1]
allf = allf.merge(meta, on="store_nbr", how="left")

rep = ROOT / "reports"
per_fold = pd.concat([score_by(g, "fold").assign(model=m) for m, g in allf.groupby("model")])
per_fold.to_csv(rep / "e2_per_fold.csv", index=False)
overall = per_fold.groupby("model")[["MAE", "RMSE", "WAPE", "RMSLE"]].agg(["mean", "std"]).round(4)
overall.sort_values(("WAPE", "mean")).to_csv(rep / "e2_overall.csv")
for seg in ["horizon", "demand_class", "family", "store_type"]:
    pd.concat([score_by(g, seg).assign(model=m) for m, g in allf.groupby("model")]).to_csv(
        rep / f"e2_by_{seg}.csv", index=False)
pd.DataFrame(timing).to_csv(rep / "e2_timing.csv", index=False)
# per-series paired comparison: share of series where xgboost beats the best baseline (MAE over all folds)
mae_s = allf.assign(ae=(allf.y - allf.yhat).abs()).groupby(["model", "series_id"]).ae.mean().unstack(0)
win = {m: float((mae_s["xgboost"] < mae_s[m]).mean()) for m in mae_s.columns if m != "xgboost"}
(rep / "runs").mkdir(exist_ok=True)
(rep / "runs/e2.json").write_text(json.dumps({"seed": SEED, "xgb_config": XGB_CFG, "ridge_alpha": RIDGE_A,
                                             "features": cols, "xgb_series_win_rate_vs": win}, indent=2))
mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
mlflow.set_experiment("rdf-e2")
for m, g in per_fold.groupby("model"):
    with mlflow.start_run(run_name=m):
        mlflow.log_params({"model": m, "seed": SEED})
        for k in ["MAE", "RMSE", "WAPE", "RMSLE"]:
            mlflow.log_metric(f"{k}_mean", float(g[k].mean()))
print(overall.sort_values(("WAPE", "mean")))
print("xgboost per-series MAE win rate:", win)
