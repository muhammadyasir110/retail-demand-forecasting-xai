"""E8 (v0.5): dependence-aware confidence intervals for the paired WAPE comparisons.

Why: the E7 intervals resample whole series. The series are Favorita store x family aggregates and
all series share the same forecast dates, so errors are correlated within stores, within families and
on the same dates. E8 recomputes the E7 comparisons with crossed store / family / date clusters
(`rdf.stats.paired_wape_multiway_bootstrap`). No forecast is refitted; existing E2/ETS forecasts and the
already-locked final-test predictions are only re-scored. The final-test rows quantify the uncertainty
of numbers that were reported once in v0.2; they are not used for any selection or tuning decision.
Output: reports/e8_dependence_bootstrap.csv
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from rdf.stats import paired_wape_multiway_bootstrap as pwb  # noqa: E402

R = ROOT / "reports"
P = ROOT / "data/processed"
f = pd.read_parquet(P / "e2_forecasts.parquet")
ets = P / "ets_forecasts.parquet"
if ets.exists():
    f = pd.concat([f, pd.read_parquet(ets)[f.columns]], ignore_index=True)
cls = pd.read_csv(P / "e7_demand_classes_daily.csv")[["series_id", "demand_class"]]
f = f.merge(cls, on="series_id", how="left")

SCHEMES = ("series", "store_family", "store_family_date")
pairs = [("xgboost", "seasonal_ma_4w"), ("xgboost", "random_forest"), ("random_forest", "seasonal_ma_4w")]
if ets.exists():
    pairs += [("xgboost", "ets_ANA"), ("ets_ANA", "seasonal_ma_4w")]
rows = []
for i, (a, b) in enumerate(pairs):
    for j, s in enumerate(SCHEMES):
        rows.append({**pwb(f, a, b, s, seed=100 * i + j), "subset": "dev folds 1-4 pooled"})
for k in sorted(f.fold.unique()):
    for j, s in enumerate(SCHEMES):
        rows.append({**pwb(f[f.fold == k], "xgboost", "seasonal_ma_4w", s, seed=1000 + 10 * int(k) + j),
                     "subset": f"dev fold {int(k)}"})
for c in ["smooth", "erratic", "intermittent", "lumpy"]:
    for j, s in enumerate(SCHEMES):
        rows.append({**pwb(f[f.demand_class == c], "xgboost", "seasonal_ma_4w", s, seed=2000 + j),
                     "subset": f"dev pooled, class {c}"})
ft = pd.read_parquet(P / "final_test_forecasts.parquet").assign(fold=0)
for i, (a, b) in enumerate([("xgboost", "seasonal_ma_4w"), ("xgboost", "random_forest")]):
    for j, s in enumerate(SCHEMES):
        rows.append({**pwb(ft, a, b, s, seed=3000 + 10 * i + j),
                     "subset": "final test (locked predictions, post-hoc uncertainty only)"})
out = pd.DataFrame(rows)
out.to_csv(R / "e8_dependence_bootstrap.csv", index=False)
print(out[["subset", "model_a", "model_b", "scheme", "dWAPE", "ci95_lo", "ci95_hi", "share_boot_a_better"]].round(4).to_string())
