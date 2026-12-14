"""E3 grouped feature ablation, E4 quantile forecasts, E5 SHAP + fold stability.

Usage: python scripts/quantile_shap_ablation.py [e3|e4|e5|all]
All runs use development folds only.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from rdf import metrics as M  # noqa: E402
from rdf.features import feature_groups  # noqa: E402
from rdf.models import XGB, feature_columns, prepare  # noqa: E402
from rdf.validation import rolling_origin_folds  # noqa: E402

WHAT = sys.argv[1] if len(sys.argv) > 1 else "all"
sel = json.loads((ROOT / "configs/selected.json").read_text())
CFG = {
    "xgb_d6_lr08": dict(max_depth=6, learning_rate=0.08, n_estimators=400),
    "xgb_d8_lr05": dict(max_depth=8, learning_rate=0.05, n_estimators=400),
    "xgb_d10_lr05_mcw50": dict(max_depth=10, learning_rate=0.05, n_estimators=400, min_child_weight=50),
}[sel["xgb"]]
D = pd.read_parquet(ROOT / "data/processed/supervised_dev.parquet")
cols = feature_columns(D)
folds = rolling_origin_folds("2017-07-30", 4, 16)
rep = ROOT / "reports"


def split(f, use_cols):
    tr, va = D[D.target_date <= f.train_end], D[D.origin == f.train_end]
    return prepare(tr, use_cols), tr.y.to_numpy(), prepare(va, use_cols), va


if WHAT in ("e3", "all"):
    groups = feature_groups(cols)
    rows = []
    for f in folds[2:]:  # folds 3-4, 250 rounds: compute-limited but identical protocol for every group
        for gname, gcols in [("none", [])] + list(groups.items()):
            use = [c for c in cols if c not in gcols]
            Xtr, ytr, Xva, va = split(f, use)
            p = XGB(**{**CFG, "n_estimators": 250}).fit(Xtr, ytr).predict(Xva)
            rows.append({"removed_group": gname, "n_removed": len(gcols), "fold": f.fold,
                         "WAPE": M.wape(va.y, p), "RMSLE": M.rmsle(va.y, p)})
            print(rows[-1], flush=True)
    r = pd.DataFrame(rows)
    full = r[r.removed_group == "none"].set_index("fold")
    r["dWAPE"] = r.apply(lambda x: x.WAPE - full.loc[x.fold, "WAPE"], axis=1)
    r["dRMSLE"] = r.apply(lambda x: x.RMSLE - full.loc[x.fold, "RMSLE"], axis=1)
    r.to_csv(rep / "e3_ablation_per_fold.csv", index=False)
    s = r.groupby("removed_group")[["dWAPE", "dRMSLE"]].agg(["mean", "std"]).round(4)
    s.to_csv(rep / "e3_ablation.csv")
    (rep / "runs/e3_groups.json").write_text(json.dumps(groups, indent=2))
    print(s)

if WHAT in ("e4", "all"):
    taus = (0.1, 0.5, 0.9)
    rows, preds = [], []
    for f in folds:
        Xtr, ytr, Xva, va = split(f, cols)
        q = {}
        for t in taus:
            q[t] = XGB(quantile_alpha=t, **CFG).fit(Xtr, ytr).predict(Xva)
        lo = np.minimum(q[0.1], q[0.9]); hi = np.maximum(q[0.1], q[0.9])  # repair any crossing
        crossing = float((q[0.1] > q[0.9]).mean())
        dfq = pd.DataFrame({"series_id": va.series_id.to_numpy(), "date": va.target_date.to_numpy(),
                            "horizon": va.horizon.to_numpy(), "fold": f.fold, "y": va.y.to_numpy(),
                            "q10": lo, "q50": q[0.5], "q90": hi})
        preds.append(dfq)
        for h, g in dfq.groupby("horizon"):
            rows.append({"fold": f.fold, "horizon": h, "coverage80": M.coverage(g.y, g.q10, g.q90),
                         "width80": M.interval_width(g.q10, g.q90),
                         "pinball10": M.pinball(g.y, g.q10, 0.1), "pinball50": M.pinball(g.y, g.q50, 0.5),
                         "pinball90": M.pinball(g.y, g.q90, 0.9), "crossing_rate": crossing})
        print(f.fold, "coverage80", M.coverage(dfq.y, dfq.q10, dfq.q90), flush=True)
    allq = pd.concat(preds, ignore_index=True)
    allq.to_parquet(ROOT / "data/processed/e4_quantiles.parquet", index=False)
    # residual-quantile baseline: point = seasonal MA, quantiles from per-series residuals of the previous fold
    e1 = pd.read_parquet(ROOT / "data/processed/e1_baseline_forecasts.parquet")
    sm = e1[e1.model == "seasonal_ma_4w"].copy()
    sm["res"] = sm.y - sm.yhat
    base_rows = []
    for k in range(2, 5):
        prev = sm[sm.fold == k - 1].groupby("series_id").res
        ql, qh = prev.quantile(0.1), prev.quantile(0.9)
        cur = sm[sm.fold == k].copy()
        cur["q10"] = np.clip(cur.yhat + cur.series_id.map(ql), 0, None)
        cur["q90"] = np.clip(cur.yhat + cur.series_id.map(qh), 0, None)
        base_rows.append({"fold": k, "coverage80": M.coverage(cur.y, cur.q10, cur.q90),
                          "width80": M.interval_width(cur.q10, cur.q90),
                          "pinball10": M.pinball(cur.y, cur.q10, 0.1), "pinball90": M.pinball(cur.y, cur.q90, 0.9)})
    r = pd.DataFrame(rows)
    r.to_csv(rep / "e4_quantile_by_horizon.csv", index=False)
    summ = {
        "xgb_quantile_folds2_4": allq[allq.fold >= 2].pipe(lambda g: {
            "coverage80": M.coverage(g.y, g.q10, g.q90), "width80": M.interval_width(g.q10, g.q90),
            "pinball10": M.pinball(g.y, g.q10, 0.1), "pinball90": M.pinball(g.y, g.q90, 0.9)}),
        "residual_quantile_baseline_folds2_4": pd.DataFrame(base_rows).mean().drop("fold").to_dict(),
        "xgb_quantile_all_folds_coverage80": M.coverage(allq.y, allq.q10, allq.q90),
    }
    (rep / "e4_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))

if WHAT in ("e5", "all"):
    rng = np.random.default_rng(0)
    imp, local = {}, []
    for f in folds:
        Xtr, ytr, Xva, va = split(f, cols)
        m = XGB(**CFG).fit(Xtr, ytr)
        idx = rng.choice(len(Xva), min(8000, len(Xva)), replace=False)
        contrib = m.m.get_booster().predict(xgb.DMatrix(Xva.iloc[idx]), pred_contribs=True)
        phi = contrib[:, :-1]  # last column = bias; values are in log1p(sales) space
        imp[f.fold] = pd.Series(np.abs(phi).mean(0), index=cols)
        if f.fold == 4:
            pd.DataFrame(phi, columns=cols).assign(series_id=va.series_id.to_numpy()[idx],
                                                   date=va.target_date.to_numpy()[idx],
                                                   horizon=va.horizon.to_numpy()[idx],
                                                   bias=contrib[:, -1]).to_parquet(
                ROOT / "data/processed/e5_shap_fold4.parquet", index=False)
            Xva.iloc[idx].assign(series_id=va.series_id.to_numpy()[idx]).to_parquet(
                ROOT / "data/processed/e5_shap_fold4_X.parquet", index=False)
        print("fold", f.fold, imp[f.fold].sort_values(ascending=False).head(5).round(4).to_dict(), flush=True)
    I = pd.DataFrame(imp)
    I["mean_abs_shap"] = I.mean(1)
    I.sort_values("mean_abs_shap", ascending=False).to_csv(rep / "e5_shap_importance.csv")
    stab = {f"{a}-{b}": float(spearmanr(I[a], I[b]).statistic) for a in imp for b in imp if a < b}
    groups = feature_groups(cols)
    grp = {g: float(I.loc[c, "mean_abs_shap"].sum()) for g, c in groups.items()}
    (rep / "e5_summary.json").write_text(json.dumps({"fold_rank_spearman": stab, "group_mean_abs_shap": grp,
                                                     "note": "SHAP in log1p(sales) units; predictive association, not causal effect"}, indent=2))
    print(stab, grp)
