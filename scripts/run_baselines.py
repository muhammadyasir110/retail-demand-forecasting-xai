"""E1: statistical baselines under rolling-origin backtesting (development period only).

Outputs: reports/e1_baselines_overall.csv, reports/e1_baselines_by_horizon.csv,
reports/runs/e1_baselines.json, MLflow run (experiment 'rdf-e1').
The final test window is NOT touched here.
"""
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402

from rdf.baselines import BASELINES  # noqa: E402
from rdf.data import load_panel  # noqa: E402
from rdf.evaluate import join_actuals, score, score_by  # noqa: E402
from rdf.validation import final_test_window, rolling_origin_folds  # noqa: E402

H, N_FOLDS = 16, 4
t0 = time.time()
panel = load_panel(ROOT / "data/raw/favorita")
dev_end, test_start, test_end = final_test_window(panel["date"].max(), H)
dev = panel[panel["date"] <= dev_end]
folds = rolling_origin_folds(dev_end, N_FOLDS, H)
recent = dev[dev["date"] >= folds[0].train_end - pd.Timedelta(days=120)]

rows = []
for f in folds:
    for name, fn in BASELINES.items():
        fc = fn(recent[recent["date"] <= f.train_end], f.train_end, H)
        fc = join_actuals(fc, recent)
        fc["model"], fc["fold"] = name, f.fold
        rows.append(fc)
res = pd.concat(rows, ignore_index=True)

per_fold = pd.concat(
    [score_by(g, "fold").assign(model=m) for m, g in res.groupby("model")], ignore_index=True
)
overall = per_fold.groupby("model")[["MAE", "RMSE", "WAPE", "RMSLE"]].agg(["mean", "std"]).round(4)
by_h = pd.concat([score_by(g, "horizon").assign(model=m) for m, g in res.groupby("model")])

out = ROOT / "reports"
(out / "runs").mkdir(parents=True, exist_ok=True)
overall.to_csv(out / "e1_baselines_overall.csv")
per_fold.to_csv(out / "e1_baselines_per_fold.csv", index=False)
by_h.to_csv(out / "e1_baselines_by_horizon.csv", index=False)
res[["series_id", "date", "horizon", "fold", "model", "yhat", "y"]].to_parquet(
    ROOT / "data/processed/e1_baseline_forecasts.parquet", index=False
)
meta = {
    "experiment": "E1 baselines",
    "folds": [f.as_dict() for f in folds],
    "final_test_window_untouched": [str(test_start.date()), str(test_end.date())],
    "horizon": H,
    "python": platform.python_version(),
    "pandas": pd.__version__,
    "runtime_s": round(time.time() - t0, 1),
}
(out / "runs/e1_baselines.json").write_text(json.dumps(meta, indent=2))

mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
mlflow.set_experiment("rdf-e1")
for m, g in per_fold.groupby("model"):
    with mlflow.start_run(run_name=m):
        mlflow.log_params({"model": m, "horizon": H, "n_folds": N_FOLDS})
        for k in ["MAE", "RMSE", "WAPE", "RMSLE"]:
            mlflow.log_metric(f"{k}_mean", float(g[k].mean()))
print(overall)
print(json.dumps(meta, indent=2))
