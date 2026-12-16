"""Author-side reproduction check (NOT independent validation).

Recomputes the headline numbers of reports/ from the saved forecast files with a separate, minimal code
path (plain numpy/pandas; no rdf.metrics, rdf.evaluate or report scripts), checks final-test isolation and
data provenance, and writes validation/VALIDATION_REPORT.md. An external reviewer can run the same script
after reproducing the pipeline (see validation/REPRODUCE.md); agreement between their run and the
committed reports is what would count as independent validation.

Exit code 1 if any check fails.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R, P = ROOT / "reports", ROOT / "data/processed"
TOL = 5e-4
checks: list[tuple[str, bool, str]] = []


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))


def wape(y, f):
    y, f = np.asarray(y, float), np.clip(np.asarray(f, float), 0, None)
    return np.abs(y - f).sum() / np.abs(y).sum()


def rmsle(y, f):
    y, f = np.asarray(y, float), np.clip(np.asarray(f, float), 0, None)
    return float(np.sqrt(np.mean((np.log1p(f) - np.log1p(y)) ** 2)))


# 1. Data provenance: checksums of raw files vs committed audit
audit = json.loads((R / "data_audit.json").read_text())
for name, e in audit["files"].items():
    p = ROOT / "data/raw/favorita" / name
    if e.get("present") and p.exists():
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        check(f"checksum {name}", h == e["sha256"], h[:12])
    elif e.get("present"):
        check(f"checksum {name}", False, "raw file missing (download from Kaggle first)")

# 2. Backtest WAPE/RMSLE per model and fold recomputed from saved forecasts
fc = pd.read_parquet(P / "e2_forecasts.parquet")
rep = pd.read_csv(R / "e2_per_fold.csv").set_index(["model", "fold"])
for (m, k), g in fc.groupby(["model", "fold"]):
    w, r = wape(g.y, g.yhat), rmsle(g.y, g.yhat)
    check(f"E2 WAPE {m} fold {k}", abs(w - rep.loc[(m, k), "WAPE"]) < TOL, f"{w:.5f} vs {rep.loc[(m, k), 'WAPE']:.5f}")
    check(f"E2 RMSLE {m} fold {k}", abs(r - rep.loc[(m, k), "RMSLE"]) < TOL, f"{r:.5f} vs {rep.loc[(m, k), 'RMSLE']:.5f}")
check("E2 forecasts only on development dates", fc.date.max() <= pd.Timestamp("2017-07-30"), str(fc.date.max().date()))

# 3. Final test recomputed from saved forecasts; lock present; test dates exact
ft = pd.read_parquet(P / "final_test_forecasts.parquet")
frep = pd.read_csv(R / "final_test.csv").set_index("model")
for m, g in ft.groupby("model"):
    w = wape(g.y, g.yhat)
    check(f"final-test WAPE {m}", abs(w - frep.loc[m, "WAPE"]) < TOL, f"{w:.5f} vs {frep.loc[m, 'WAPE']:.5f}")
check("final-test window exact", ft.date.min() == pd.Timestamp("2017-07-31") and ft.date.max() == pd.Timestamp("2017-08-15"))
check("final-test lock file present", (R / "final_test_meta.json").exists())

# 4. Final-test isolation in the development table and tuning record
dev = pd.read_parquet(P / "supervised_dev.parquet", columns=["target_date", "origin"])
check("development table has no final-test targets", dev.target_date.max() <= pd.Timestamp("2017-07-30"), str(dev.target_date.max().date()))
tun = pd.read_csv(R / "tuning.csv")
check("tuning used folds 1-3 only", set(tun.fold) <= {1, 2, 3}, str(sorted(set(tun.fold))))
for f in ("e7_seed_forecasts.parquet", "ets_forecasts.parquet", "tcn_forecasts.parquet", "e4_quantiles.parquet"):
    d = pd.read_parquet(P / f, columns=["date"])
    check(f"{f} only on development dates", d.date.max() <= pd.Timestamp("2017-07-30"), str(d.date.max().date()))
for nm in ("e7_stress_quake.parquet", "e7_stress_holiday.parquet"):
    d = pd.read_parquet(P / nm, columns=["date"])
    check(f"{nm} before the final test", d.date.max() < pd.Timestamp("2017-07-31"), str(d.date.max().date()))
# scripts other than evaluate_final.py must not reference the test window
# a date used as a value (a string constant that IS a date), not a date mentioned in prose or docstrings
import ast  # noqa: E402
import re  # noqa: E402

offenders = []
for s in sorted((ROOT / "scripts").glob("*.py")):
    if s.name == "evaluate_final.py":
        continue
    for node in ast.walk(ast.parse(s.read_text())):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", node.value):
            if pd.Timestamp(node.value) >= pd.Timestamp("2017-07-31"):
                offenders.append(f"{s.name}:{node.lineno}")
check("no script except evaluate_final.py uses a final-test date as a value", not offenders, ", ".join(offenders))
try:
    log = subprocess.run(["git", "-C", str(ROOT), "log", "--format=%h %s", "--", "reports/final_test.csv"],
                         capture_output=True, text=True, check=True).stdout.strip().splitlines()
    check("final_test.csv written in exactly one commit", len(log) == 1, " | ".join(log))
except Exception as e:  # noqa: BLE001
    check("final_test.csv git history readable", False, str(e))

# 5. ETS, seeds, TCN recomputed
ets = pd.read_parquet(P / "ets_forecasts.parquet")
erep = pd.read_csv(R / "ets_per_fold.csv").set_index(["model", "fold"])
for (m, k), g in ets.groupby(["model", "fold"]):
    check(f"ETS WAPE {m} fold {k}", abs(wape(g.y, g.yhat) - erep.loc[(m, k), "WAPE"]) < TOL)
sd = pd.read_parquet(P / "e7_seed_forecasts.parquet")
srep = pd.read_csv(R / "e7_seeds.csv").set_index(["fold", "seed"])
for (k, s), g in sd.groupby(["fold", "seed"]):
    check(f"seed WAPE fold {k} seed {s}", abs(wape(g.y, g.yhat) - srep.loc[(k, s), "WAPE"]) < TOL)
tc = pd.read_parquet(P / "tcn_forecasts.parquet")
trep = pd.read_csv(R / "tcn_per_fold.csv").set_index("fold")
for k, g in tc.groupby("fold"):
    check(f"TCN WAPE fold {k}", abs(wape(g.y, g.yhat) - trep.loc[k, "WAPE"]) < TOL)

# 6. Paired bootstrap CI re-estimated with a different resampling seed (should agree to ~0.002)
pooled = pd.read_csv(R / "e7_bootstrap_ci.csv")
pooled = pooled[(pooled.model_a == "xgboost") & (pooled.model_b == "seasonal_ma_4w") & pooled.fold.isna() & pooled.segment.isna()].iloc[0]
a = fc[fc.model == "xgboost"].set_index(["series_id", "date", "fold"]).sort_index()
b = fc[fc.model == "seasonal_ma_4w"].set_index(["series_id", "date", "fold"]).sort_index().loc[a.index]
g = pd.DataFrame({"s": a.index.get_level_values(0), "ea": (a.y - a.yhat.clip(lower=0)).abs().to_numpy(),
                  "eb": (b.y - b.yhat.clip(lower=0)).abs().to_numpy(), "ay": a.y.to_numpy()}).groupby("s").sum()
rng = np.random.default_rng(12345)
ii = rng.integers(0, len(g), (2000, len(g)))
d = (g.ea.to_numpy()[ii].sum(1) - g.eb.to_numpy()[ii].sum(1)) / g.ay.to_numpy()[ii].sum(1)
lo, hi = np.quantile(d, [0.025, 0.975])
check("bootstrap CI reproduced (other seed, ±0.002)", abs(lo - pooled.ci95_lo) < 0.002 and abs(hi - pooled.ci95_hi) < 0.002,
      f"[{lo:.4f}, {hi:.4f}] vs [{pooled.ci95_lo:.4f}, {pooled.ci95_hi:.4f}]")

# 7. Conformal summary recomputed from quantiles for the uncalibrated interval
q = pd.read_parquet(P / "e4_quantiles.parquet")
q = q[q.fold >= 2]
cov = float(((q.y >= q.q10) & (q.y <= q.q90)).mean())
crep = pd.read_csv(R / "conformal_summary.csv", index_col=0).loc["uncalibrated", "coverage"]
check("uncalibrated 80% coverage (folds 2-4)", abs(cov - crep) < TOL, f"{cov:.4f} vs {crep:.4f}")

# 8. Artifact manifest
# E8 (v0.5): dependence-aware intervals. Point estimates recomputed here directly from the forecast files
# (a different code path from rdf.stats); final-test points cross-checked against final_test.csv.
e8 = pd.read_csv(R / "e8_dependence_bootstrap.csv")
check("E8: 3 schemes per comparison, all intervals contain the point",
      (e8.groupby(["subset", "model_a", "model_b"]).scheme.nunique() == 3).all()
      and ((e8.ci95_lo <= e8.dWAPE) & (e8.dWAPE <= e8.ci95_hi)).all())
_f = pd.read_parquet(ROOT / "data/processed/e2_forecasts.parquet")


def _wape(g):
    return (g.y - g.yhat.clip(lower=0)).abs().sum() / g.y.abs().sum()


for a_, b_ in (("xgboost", "seasonal_ma_4w"), ("xgboost", "random_forest")):
    v = _wape(_f[_f.model == a_]) - _wape(_f[_f.model == b_])
    r = e8[(e8.subset == "dev folds 1-4 pooled") & (e8.model_a == a_) & (e8.model_b == b_)].dWAPE.iloc[0]
    check(f"E8 pooled dWAPE {a_} - {b_} recomputed", abs(v - r) < 1e-9, f"{v:.5f} vs {r:.5f}")
    rf = e8[e8.subset.str.startswith("final test") & (e8.model_a == a_) & (e8.model_b == b_)].dWAPE.iloc[0]
    vf = frep.loc[a_, "WAPE"] - frep.loc[b_, "WAPE"]
    check(f"E8 final-test dWAPE {a_} - {b_} = final_test.csv", abs(vf - rf) < 1e-6, f"{vf:.5f} vs {rf:.5f}")
check("E8 conclusion: XGB vs seasonal MA (pooled dev, final test) excludes zero under store x family x date",
      (e8[(e8.scheme == "store_family_date") & (e8.model_a == "xgboost") & (e8.model_b == "seasonal_ma_4w")
          & e8.subset.isin(["dev folds 1-4 pooled", "final test (locked predictions, post-hoc uncertainty only)"])].ci95_hi < 0).all())

man = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(R.rglob("*")) if p.is_file() and "archive" not in p.parts}
(ROOT / "validation/MANIFEST_reports.json").write_text(json.dumps(man, indent=1))

n_fail = sum(not ok for _, ok, _ in checks)
lines = ["# Validation report (author-side reproduction, not independent validation)", "",
         f"Checks: {len(checks)}; passed: {len(checks) - n_fail}; failed: {n_fail}. Tolerance for recomputed metrics: {TOL}.", "",
         "| Check | Result | Detail |", "|---|---|---|"]
lines += [f"| {n} | {'PASS' if ok else 'FAIL'} | {d} |" for n, ok, d in checks]
lines += ["", f"Report-artifact manifest: `validation/MANIFEST_reports.json` ({len(man)} files, SHA-256)."]
(ROOT / "validation/VALIDATION_REPORT.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines[:4]))
for n, ok, d in checks:
    if not ok:
        print("FAIL:", n, d)
sys.exit(1 if n_fail else 0)
