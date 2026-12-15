"""Conformal calibration of the E4 XGBoost quantile intervals (development folds only).

Base interval: [q10, q90] from E4 (nominal 80%). Target miscoverage alpha = 0.2.
Conformity score (CQR, Romano et al. 2019):  E = max(q10 - y, y - q90).
Temporal split-conformal: scores from EARLIER folds calibrate a LATER fold; evaluated on folds 2-4.

Variants
  uncalibrated         : E4 interval as is
  cqr_prev             : calibrate on the immediately previous fold only
  cqr_expanding        : calibrate on all previous folds
  cqr_prev_horizon     : Mondrian by horizon (one correction per h), previous fold
  cqr_prev_class       : Mondrian by demand class (daily-history labels), previous fold
  cqr_scaled_prev      : scaled score E / (q90 - q10 + 1), previous fold (width-proportional correction)
Correction: Qhat = ceil((n+1)(1-alpha))/n empirical quantile of calibration scores; interval
[q10 - Qhat, q90 + Qhat] (Qhat may be negative = shrink), lower end clipped at 0.

Guarantee caveat: split-conformal coverage holds under exchangeability of calibration and test
scores. Successive 16-day blocks of a sales panel are not exchangeable (trend, seasonality,
shared shocks; Barber et al. 2023), so all coverage below is EMPIRICAL, not guaranteed. Marginal
coverage of daily intervals also says nothing directly about lead-time demand or service levels.
Outputs: reports/conformal_*.csv, reports/conformal_summary.json, reports/figures/conformal_*.png
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ALPHA = 0.2
R = ROOT / "reports"
q = pd.read_parquet(ROOT / "data/processed/e4_quantiles.parquet")
cls = pd.read_csv(ROOT / "data/processed/e7_demand_classes_daily.csv")[["series_id", "demand_class"]]
q = q.merge(cls, on="series_id", how="left")
q["score"] = np.maximum(q.q10 - q.y, q.y - q.q90)
q["w"] = q.q90 - q.q10 + 1.0
q["score_scaled"] = q.score / q.w


def qhat(s: np.ndarray) -> float:
    n = len(s)
    k = min(np.ceil((n + 1) * (1 - ALPHA)) / n, 1.0)
    return float(np.quantile(s, k, method="higher"))


def interval_score(y, lo, hi):
    """Winkler / interval score for a central (1-alpha) interval (Gneiting & Raftery 2007); lower is better."""
    return (hi - lo) + (2 / ALPHA) * (lo - y) * (y < lo) + (2 / ALPHA) * (y - hi) * (y > hi)


def evaluate(df, lo, hi, name):
    d = df.assign(lo=np.clip(lo, 0, None), hi=hi)
    d["cov"] = (d.y >= d.lo) & (d.y <= d.hi)
    d["width"] = d.hi - d.lo
    d["iscore"] = interval_score(d.y, d.lo, d.hi)
    d["method"] = name
    return d[["series_id", "date", "horizon", "fold", "demand_class", "y", "q10", "lo", "hi", "cov", "width", "iscore", "method"]]


out = []
for k in (2, 3, 4):
    te = q[q.fold == k]
    prev = q[q.fold == k - 1]
    allprev = q[q.fold < k]
    out.append(evaluate(te, te.q10, te.q90, "uncalibrated"))
    Q = qhat(prev.score.to_numpy())
    out.append(evaluate(te, te.q10 - Q, te.q90 + Q, "cqr_prev"))
    Q = qhat(allprev.score.to_numpy())
    out.append(evaluate(te, te.q10 - Q, te.q90 + Q, "cqr_expanding"))
    Qh = prev.groupby("horizon").score.apply(lambda s: qhat(s.to_numpy()))
    c = te.horizon.map(Qh)
    out.append(evaluate(te, te.q10 - c, te.q90 + c, "cqr_prev_horizon"))
    Qc = prev.groupby("demand_class").score.apply(lambda s: qhat(s.to_numpy()))
    c = te.demand_class.map(Qc).fillna(qhat(prev.score.to_numpy()))
    out.append(evaluate(te, te.q10 - c, te.q90 + c, "cqr_prev_class"))
    Qs = qhat(prev.score_scaled.to_numpy())
    out.append(evaluate(te, te.q10 - Qs * te.w, te.q90 + Qs * te.w, "cqr_scaled_prev"))
    # Mondrian on a quantity KNOWN at prediction time: whether the lower quantile is 0.
    # Group q10>0: two-sided CQR in log1p space (scores are continuous there).
    # Group q10==0: the lower end is pinned at 0, so only the upper end is calibrated
    # (one-sided score y - q90 in log1p space, quantile 1-alpha).
    lo, hi = te.q10.copy(), te.q90.copy()
    for grp_mask_prev, grp_mask_te, two_sided in ((prev.q10 > 0, te.q10 > 0, True), (prev.q10 <= 0, te.q10 <= 0, False)):
        p, t = prev[grp_mask_prev], te[grp_mask_te]
        ly, l10, l90 = np.log1p(p.y), np.log1p(p.q10), np.log1p(p.q90)
        s = np.maximum(l10 - ly, ly - l90) if two_sided else (ly - l90)
        Qg = qhat(s.to_numpy())
        if two_sided:
            lo[grp_mask_te] = np.expm1(np.log1p(t.q10) - Qg)
        hi[grp_mask_te] = np.expm1(np.log1p(t.q90) + Qg)
    out.append(evaluate(te, lo, hi, "cqr_log_mondrian_q10zero"))
res = pd.concat(out, ignore_index=True)
res["y_is_zero"] = np.where(res.y == 0, "y=0 (diagnostic)", "y>0 (diagnostic)")

summ = res.groupby("method").agg(coverage=("cov", "mean"), mean_width=("width", "mean"),
                                 median_width=("width", "median"), interval_score=("iscore", "mean")).round(4)
per_fold = res.groupby(["method", "fold"]).agg(coverage=("cov", "mean"), mean_width=("width", "mean"),
                                               interval_score=("iscore", "mean")).round(4)
by_h = res.groupby(["method", "horizon"])["cov"].mean().unstack(0).round(4)
by_c = res.groupby(["method", "demand_class"])["cov"].mean().unstack(0).round(4)
# series-level conditional coverage: how many series are badly covered (< 0.6) per method
ser = res.groupby(["method", "series_id"])["cov"].mean().unstack(0)
cond = pd.DataFrame({"share_series_cov_below_0.6": (ser < 0.6).mean(), "share_series_cov_above_0.95": (ser > 0.95).mean()}).round(4)
summ.to_csv(R / "conformal_summary.csv")
per_fold.to_csv(R / "conformal_per_fold.csv")
by_h.to_csv(R / "conformal_by_horizon.csv")
by_c.to_csv(R / "conformal_by_class.csv")
cond.to_csv(R / "conformal_series_conditional.csv")
by_z = res.groupby(["method", "y_is_zero"])["cov"].mean().unstack(0).round(4)
by_z.to_csv(R / "conformal_by_zero_outcome_diagnostic.csv")
share_zero_cells = float((res[res.method == "uncalibrated"].y == 0).mean())
(R / "conformal_summary.json").write_text(json.dumps({
    "alpha": ALPHA, "evaluated_folds": [2, 3, 4], "calibration": "temporal (earlier folds only)",
    "guarantee": "none under temporal dependence; empirical coverage only",
    "final_test_used": False, "share_cells_zero_sales": share_zero_cells}, indent=2))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for mth in ("uncalibrated", "cqr_prev", "cqr_prev_class", "cqr_log_mondrian_q10zero"):
    ax[0].plot(by_h.index, by_h[mth], "o-", ms=3, label=mth)
ax[0].axhline(0.8, c="k", ls="--", lw=1)
ax[0].set(xlabel="Horizon", ylabel="Empirical coverage", title="Coverage by horizon (folds 2–4)")
ax[0].legend(fontsize=8)
ax[1].scatter(summ.mean_width, summ.coverage)
for mth, r in summ.iterrows():
    ax[1].annotate(mth, (r.mean_width, r.coverage), fontsize=7)
ax[1].axhline(0.8, c="k", ls="--", lw=1)
ax[1].set(xlabel="Mean width (units)", ylabel="Coverage", title="Coverage vs width")
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(R / "figures/conformal.png", dpi=150)
print(summ.to_string(), "\n", per_fold.to_string(), "\n", by_c.to_string(), "\n", cond.to_string(), "\n", by_z.to_string(), share_zero_cells)
