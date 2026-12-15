"""Temporal CNN under the identical 4-fold protocol, with a decision rule fixed in advance.

Decision rule (recorded in docs/RESEARCH_DESIGN.md change log BEFORE this script was run):
the TCN is considered justified only if its mean WAPE over the 4 folds is at least 0.005
lower than XGBoost's (0.1229) AND it is not worse than XGBoost on more than one fold.

Budget: one architecture (rdf/tcn.py), seed 0, 8 epochs, Adam 1e-3, batch 512; epoch chosen
on an inner validation set = the last 2 training origins of each fold (no fold data used).
Training origins: every 3 days from 2015-08-01 with targets <= fold origin, so all weekdays appear as
origins (v1 used a weekly stride, which made every training origin a Saturday while fold origins fall on
other weekdays; v1 results are kept in reports/tcn_v1_weekly_origins_*).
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
import torch  # noqa: E402

from rdf import metrics as M  # noqa: E402
from rdf.dataset import favorita_matrices  # noqa: E402
from rdf.tcn import H, make_windows, predict_log, train_tcn  # noqa: E402
from rdf.validation import rolling_origin_folds  # noqa: E402

t0 = time.time()
m = favorita_matrices(ROOT / "data/raw/favorita")
dates = m["dates"]
fam = m["static"]["family"].to_numpy().astype(np.int64)
store = (m["static"]["store_nbr"].to_numpy() - 1).astype(np.int64)
fam_t, store_t = torch.tensor(fam), torch.tensor(store)
rows, preds, logs = [], [], []
for f in rolling_origin_folds("2017-07-30", 4, H):
    o_last = dates.get_loc(f.train_end)
    origins = pd.date_range("2015-08-01", f.train_end - pd.Timedelta(days=H), freq="3D")
    oi = dates.get_indexer(origins)
    tr_idx, inner_idx = oi[:-2], oi[-2:]
    train = make_windows(m, tr_idx)
    inner = make_windows(m, inner_idx)
    model, hist = train_tcn(train, fam, store, epochs=8, seed=0, val=inner,
                            log=lambda d, k=f.fold: print(k, d, round(time.time() - t0), flush=True))
    logs += [{**h, "fold": f.fold} for h in hist]
    test = make_windows(m, np.array([o_last]))
    p = np.clip(np.expm1(predict_log(model, test, fam_t, store_t).numpy()), 0, None)
    y = np.expm1(test["y"].numpy())
    rows.append({"fold": f.fold, "WAPE": M.wape(y.ravel(), p.ravel()), "RMSLE": M.rmsle(y.ravel(), p.ravel()),
                 "MAE": M.mae(y.ravel(), p.ravel()), "RMSE": M.rmse(y.ravel(), p.ravel()),
                 "n_train_windows": len(train["y"]), "best_epoch": int(np.nanargmin([h["inner_val_mse"] for h in hist]) + 1)})
    preds.append(pd.DataFrame({"series_id": np.repeat(m["series_ids"], H), "date": np.tile(dates[o_last + 1:o_last + H + 1], len(fam)),
                               "horizon": np.tile(np.arange(1, H + 1), len(fam)), "fold": f.fold, "model": "tcn",
                               "yhat": p.ravel(), "y": np.round(y.ravel(), 6)}))
    print(rows[-1], flush=True)
res = pd.DataFrame(rows)
res.to_csv(ROOT / "reports/tcn_per_fold.csv", index=False)
pd.DataFrame(logs).to_csv(ROOT / "reports/tcn_training_log.csv", index=False)
pd.concat(preds).to_parquet(ROOT / "data/processed/tcn_forecasts.parquet", index=False)
xgb = pd.read_csv(ROOT / "reports/e2_per_fold.csv").query("model == 'xgboost'").set_index("fold").WAPE
diff = res.set_index("fold").WAPE - xgb
decision = {"tcn_mean_WAPE": float(res.WAPE.mean()), "xgb_mean_WAPE": float(xgb.mean()),
            "mean_diff": float(diff.mean()), "folds_tcn_worse": int((diff > 0).sum()),
            "justified": bool(diff.mean() <= -0.005 and (diff > 0).sum() <= 1),
            "runtime_s": round(time.time() - t0)}
(ROOT / "reports/tcn_decision.json").write_text(json.dumps(decision, indent=2))
mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
mlflow.set_experiment("rdf-tcn")
with mlflow.start_run(run_name="tcn_v1"):
    mlflow.log_params({"channels": 32, "dilations": "1,2,4,8", "past": 56, "epochs": 8, "lr": 1e-3, "seed": 0,
                       "origin_stride_days": 3, "run": "v2"})
    mlflow.log_metrics({k: v for k, v in decision.items() if isinstance(v, float)})
print(res.round(4).to_string(), "\n", json.dumps(decision, indent=2))
