"""E7 (refitting part): seed robustness and unusual-period stress folds. Development data only.

a) XGBoost (selected config) refit with seeds 1 and 2 on folds 1-4; seed 0 is E2.
b) Two extra 16-day stress folds outside the main backtest, chosen BEFORE looking at
   any result because they contain known unusual periods:
     quake   : origin 2016-04-15 (the 16 Apr 2016 Ecuador earthquake and its aftermath)
     holiday : origin 2016-12-15 (Christmas closure and New Year in the window)
   Models: XGBoost (seed 0) trained on targets <= origin, plus seasonal naive and seasonal MA.
Outputs: data/processed/e7_*.parquet, reports/e7_seeds.csv, reports/e7_stress_folds.csv; MLflow 'rdf-e7'.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402

from rdf.baselines import BASELINES  # noqa: E402
from rdf.data import load_panel  # noqa: E402
from rdf.dataset import favorita_matrices, supervised_table  # noqa: E402
from rdf.evaluate import join_actuals, score  # noqa: E402
from rdf.models import XGB, feature_columns, prepare  # noqa: E402
from rdf.validation import rolling_origin_folds  # noqa: E402

CFG = dict(max_depth=8, learning_rate=0.05, n_estimators=400)
D = pd.read_parquet(ROOT / "data/processed/supervised_dev.parquet")
cols = feature_columns(D)
mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
mlflow.set_experiment("rdf-e7")
t0 = time.time()

rows, preds = [], []
for f in rolling_origin_folds("2017-07-30", 4, 16):
    tr, va = D[D.target_date <= f.train_end], D[D.origin == f.train_end]
    Xtr, Xva = prepare(tr, cols), prepare(va, cols)
    for seed in (1, 2):
        p = XGB(seed=seed, **CFG).fit(Xtr, tr.y.to_numpy()).predict(Xva)
        rows.append({"fold": f.fold, "seed": seed, **score(pd.DataFrame({"y": va.y.to_numpy(), "yhat": p}))})
        preds.append(pd.DataFrame({"series_id": va.series_id.to_numpy(), "date": va.target_date.to_numpy(),
                                   "horizon": va.horizon.to_numpy(), "fold": f.fold, "seed": seed, "yhat": p,
                                   "y": va.y.to_numpy()}))
        print(rows[-1], round(time.time() - t0), flush=True)
pd.DataFrame(rows).to_csv(ROOT / "reports/e7_seeds.csv", index=False)
pd.concat(preds).to_parquet(ROOT / "data/processed/e7_seed_forecasts.parquet", index=False)

m = favorita_matrices(ROOT / "data/raw/favorita")
panel = load_panel(ROOT / "data/raw/favorita")
stress = []
for name, origin in (("quake", "2016-04-15"), ("holiday", "2016-12-15")):
    o = pd.Timestamp(origin)
    tr = D[D.target_date <= o]
    va = supervised_table(m, [o], range(1, 17))
    p = XGB(seed=0, **CFG).fit(prepare(tr, cols), tr.y.to_numpy()).predict(prepare(va, cols))
    frames = [pd.DataFrame({"series_id": va.series_id.to_numpy(), "date": va.target_date.to_numpy(),
                            "horizon": va.horizon.to_numpy(), "y": va.y.to_numpy(), "yhat": p, "model": "xgboost"})]
    for bname, fn in BASELINES.items():
        fc = join_actuals(fn(panel[panel.date <= o], o, 16), panel)
        frames.append(fc.assign(model=bname)[["series_id", "date", "horizon", "y", "yhat", "model"]])
    allp = pd.concat(frames, ignore_index=True).assign(stress_fold=name, origin=origin)
    allp.to_parquet(ROOT / f"data/processed/e7_stress_{name}.parquet", index=False)
    for mname, g in allp.groupby("model"):
        stress.append({"stress_fold": name, "origin": origin, "model": mname, "n_train_rows": len(tr), **score(g)})
    print(name, round(time.time() - t0), flush=True)
st = pd.DataFrame(stress)
st.to_csv(ROOT / "reports/e7_stress_folds.csv", index=False)
with mlflow.start_run(run_name="e7_refits"):
    mlflow.log_params({"config": str(CFG), "seeds": "1,2", "stress_origins": "2016-04-15,2016-12-15"})
    s = pd.DataFrame(rows)
    mlflow.log_metric("xgb_seed_wape_std_mean_over_folds", float(s.groupby("fold").WAPE.std().mean()))
    for _, r in st.iterrows():
        mlflow.log_metric(f"WAPE_{r.stress_fold}_{r.model}", float(r.WAPE))
print(pd.DataFrame(rows).round(4).to_string(), "\n", st.round(4).to_string())
