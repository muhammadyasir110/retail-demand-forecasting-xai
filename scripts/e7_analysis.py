"""E7 (analysis part, no refitting) + correction of the E6 segment labels.

1. Demand classes recomputed from the FULL daily history in the 365 days before the
   first fold origin (fixes audit issue 1); original table kept as e2_by_demand_class.csv.
2. Re-scores existing (unchanged) E1/E2/ETS forecasts by corrected class, by history length,
   by promotion status of the target cell, and by horizon.
3. Series-bootstrap 95% CIs for paired WAPE differences (rdf.stats).
Outputs: reports/e7_*.csv / .json. Development folds only.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rdf.data import load_panel  # noqa: E402
from rdf.demand_class import adi_cv2, classify  # noqa: E402
from rdf.evaluate import score_by  # noqa: E402
from rdf.stats import paired_wape_bootstrap  # noqa: E402
from rdf.validation import rolling_origin_folds  # noqa: E402

R = ROOT / "reports"
folds = rolling_origin_folds("2017-07-30", 4, 16)
first_origin = folds[0].train_end
panel = load_panel(ROOT / "data/raw/favorita")
W = panel.pivot(index="series_id", columns="date", values="y")
P = panel.pivot(index="series_id", columns="date", values="onpromotion")

hist = W.loc[:, first_origin - pd.Timedelta(days=364):first_origin]
cls = pd.DataFrame([{"series_id": s, **dict(zip(("adi", "cv2"), adi_cv2(r)))} for s, r in zip(hist.index, hist.to_numpy())])
cls["demand_class"] = [classify(a, c) for a, c in zip(cls.adi, cls.cv2)]
first_sale = (W > 0).idxmax(axis=1).where((W > 0).any(axis=1))
days = (first_origin - first_sale).dt.days
cls["history_bucket"] = pd.cut(days.reindex(cls.series_id).fillna(-1).to_numpy(),
                               [-2, 0, 365, 730, 10_000], labels=["never_sold", "<1y", "1-2y", ">2y"]).astype(str)
cls.to_csv(ROOT / "data/processed/e7_demand_classes_daily.csv", index=False)  # per-series statistics: not published
cls.groupby(["demand_class", "history_bucket"]).size().rename("n_series").to_csv(R / "e7_demand_class_counts.csv")

f = pd.read_parquet(ROOT / "data/processed/e2_forecasts.parquet")
ets_p = ROOT / "data/processed/ets_forecasts.parquet"
if ets_p.exists():
    f = pd.concat([f, pd.read_parquet(ets_p)[f.columns]], ignore_index=True)
f = f.merge(cls[["series_id", "demand_class", "history_bucket"]], on="series_id", how="left")
promo = P.stack().rename("promo").reset_index()
f = f.merge(promo, on=["series_id", "date"], how="left")
f["promo_cell"] = np.where(f.promo > 0, "on_promotion", "no_promotion")

out = {}
for seg in ("demand_class", "history_bucket", "promo_cell"):
    t = pd.concat([score_by(g, seg).assign(model=m) for m, g in f.groupby("model")])
    t.to_csv(R / f"e7_by_{seg}.csv", index=False)
    out[seg] = t.pivot(index=seg, columns="model", values="WAPE").round(4)
old = pd.read_csv(R / "e2_by_demand_class.csv").pivot(index="demand_class", columns="model", values="n")
new = f.groupby(["demand_class", "model"]).size().unstack()
pd.DataFrame({"cells_weekly_label": old["xgboost"], "cells_daily_label": new["xgboost"]}).to_csv(
    R / "e7_label_fix_counts.csv")

pairs = [("xgboost", "seasonal_ma_4w"), ("xgboost", "random_forest"), ("random_forest", "seasonal_ma_4w")]
if ets_p.exists():
    pairs += [("xgboost", "ets_ANA"), ("ets_ANA", "seasonal_ma_4w")]
boot = [paired_wape_bootstrap(f, a, b) for a, b in pairs]
for k in folds:
    boot.append({**paired_wape_bootstrap(f[f.fold == k.fold], "xgboost", "seasonal_ma_4w"), "fold": k.fold})
for c in sorted(f.demand_class.dropna().unique()):
    boot.append({**paired_wape_bootstrap(f[f.demand_class == c], "xgboost", "seasonal_ma_4w"), "segment": c})
pd.DataFrame(boot).to_csv(R / "e7_bootstrap_ci.csv", index=False)

hz = []
for h, g in f[f.model.isin(["xgboost", "seasonal_ma_4w"])].groupby("horizon"):
    hz.append({**paired_wape_bootstrap(g, "xgboost", "seasonal_ma_4w", n_boot=1000), "horizon": h})
pd.DataFrame(hz).to_csv(R / "e7_bootstrap_by_horizon.csv", index=False)
for k, v in out.items():
    print(k, "\n", v)
print(pd.DataFrame(boot).round(4).to_string())
