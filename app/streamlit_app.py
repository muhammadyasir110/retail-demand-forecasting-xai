"""Interactive explorer for the forecasting study. Every number shown is read from files written by
the experiment scripts (reports/, data/processed/); nothing is hard-coded.

Two modes, chosen automatically:
  full   : local use after running the pipeline; series-level views need data/processed/*.parquet,
           which contain Kaggle-derived sales and must not be redistributed.
  public : only aggregated reports/ files are present (e.g. a public deployment); series-level views
           are disabled. Force with env RDF_PUBLIC_MODE=1.
Run: streamlit run app/streamlit_app.py
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
P, R = ROOT / "data/processed", ROOT / "reports"
PUBLIC = os.environ.get("RDF_PUBLIC_MODE") == "1" or not (P / "e2_forecasts.parquet").exists()
st.set_page_config(page_title="Multi-horizon demand forecasting (Favorita)", layout="wide")
st.title("Explainable multi-horizon retail demand forecasting")
st.caption("Corporación Favorita data (Kaggle; academic, non-commercial use). "
           + ("**Public mode:** aggregated results only." if PUBLIC else "Full local mode."))


def csv(name, **kw):
    p = R / name
    if not p.exists():
        st.info(f"`reports/{name}` not found — run the corresponding script (see README).")
        return None
    return pd.read_csv(p, **kw)


def jsn(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def load_parquet(name):
    p = P / name
    return pd.read_parquet(p) if p.exists() else None


tabs = st.tabs(["About", "Accuracy", "Robustness & ETS", "Uncertainty & conformal", "Explanations", "Temporal CNN",
                "Final test", "Series explorer"])

with tabs[0]:
    st.markdown("""
**Problem.** Forecast daily unit sales of 1,782 store × product-family series, 1–16 days ahead, with calibrated uncertainty and explanations.

**Data.** Kaggle *Store Sales – Time Series Forecasting* (Favorita, Ecuador, 2013-01-01 to 2017-08-15). The data is not redistributed; checksums are in `reports/data_audit.json`.

**Models.** Seasonal naive, moving averages, ETS, Ridge, Random Forest, XGBoost (point and quantile), and a Temporal CNN.

**Protocol.** A 4-fold rolling-origin backtest with 16-day windows ending 2017-07-30, and one untouched final test (2017-07-31 to 08-15) evaluated once.

**Explanations.** SHAP describes how the model uses its inputs. It shows **predictive association, not causal effect**.

**Limitations.**
- Sales are censored demand.
- The data covers one retailer and one country.
- The M5 replication is pending (it needs acceptance of the Kaggle M5 rules).
- Conformal intervals reach marginal but not conditional calibration.
- Confidence intervals resample stores, families and dates (v0.5); claims and their evidence class: docs/CLAIMS.md.
""")
    s = jsn("final_test_meta.json")
    if s:
        st.write(f"Final test evaluated once at {s['evaluated_at']} on {s['n_cells']} cells.")

with tabs[1]:
    o = csv("e2_overall.csv", header=[0, 1], index_col=0)
    if o is not None:
        st.subheader("Backtest accuracy (mean ± std over 4 folds)")
        st.dataframe(o.round(4), width="stretch")
    e = csv("ets_per_fold.csv")
    h = csv("e2_by_horizon.csv")
    if h is not None:
        fig = go.Figure()
        for m, g in h.groupby("model"):
            fig.add_scatter(x=g.horizon, y=g.WAPE, mode="lines+markers", name=m)
        if e is not None:
            eh = csv("ets_by_horizon.csv")
            for m, g in eh.groupby("model"):
                fig.add_scatter(x=g.horizon, y=g.WAPE, mode="lines", name=m, line=dict(dash="dot"))
        fig.update_layout(xaxis_title="Horizon (days)", yaxis_title="WAPE", height=400)
        st.plotly_chart(fig, width="stretch")
    st.caption("WAPE = Σ|y−ŷ| / Σ|y|.")

with tabs[2]:
    b = csv("e7_bootstrap_ci.csv")
    if b is not None:
        st.subheader("Paired WAPE differences, series-bootstrap 95% CI (approximate; see RESULTS.md)")
        st.dataframe(b.round(4), width="stretch")
    seg = st.selectbox("Segment (corrected daily-history labels)", ["demand_class", "history_bucket", "promo_cell"])
    t = csv(f"e7_by_{seg}.csv")
    if t is not None:
        st.dataframe(t.pivot(index=seg, columns="model", values="WAPE").round(4), width="stretch")
    s = csv("e7_stress_folds.csv")
    if s is not None:
        st.subheader("Stress folds (earthquake 2016, Christmas/New Year)")
        st.dataframe(s.round(4), width="stretch")
    sd = csv("e7_seeds.csv")
    if sd is not None:
        st.subheader("Seed sensitivity (XGBoost)")
        st.dataframe(sd.round(4), width="stretch")

with tabs[3]:
    c = csv("conformal_summary.csv", index_col=0)
    if c is not None:
        st.subheader("Interval calibration, nominal 80% (development folds 2–4)")
        st.dataframe(c.round(4), width="stretch")
        bh = csv("conformal_by_horizon.csv", index_col=0)
        fig = go.Figure()
        for col in bh.columns:
            fig.add_scatter(x=bh.index, y=bh[col], name=col, mode="lines+markers")
        fig.add_hline(y=0.8, line_dash="dash", annotation_text="nominal 0.80")
        fig.update_layout(xaxis_title="Horizon", yaxis_title="Empirical coverage", height=380)
        st.plotly_chart(fig, width="stretch")
        st.dataframe(csv("conformal_by_class.csv", index_col=0).round(4), width="stretch")
        st.warning("Coverage is empirical: successive time blocks are not exchangeable, so no conformal guarantee "
                   "applies. Daily interval coverage does not imply an inventory fill rate or service level.")

with tabs[4]:
    imp = csv("e5_shap_importance.csv", index_col=0)
    if imp is not None:
        st.warning("SHAP values (log1p(sales) units) describe model behaviour: predictive association, not causation.")
        top = imp["mean_abs_shap"].head(20)[::-1]
        st.plotly_chart(go.Figure(go.Bar(x=top.values, y=top.index, orientation="h")).update_layout(
            height=520, xaxis_title="mean |SHAP|, averaged over folds"), width="stretch")
        st.json(jsn("e5_summary.json"))
    ab = csv("e3_ablation.csv", header=[0, 1], index_col=0)
    if ab is not None:
        st.subheader("Grouped feature ablation (ΔWAPE when the group is removed)")
        st.dataframe(ab.round(4), width="stretch")
    if not PUBLIC:
        shap = load_parquet("e5_shap_fold4.parquet")
        shapX = load_parquet("e5_shap_fold4_X.parquet")
        if shap is not None and shapX is not None:
            st.subheader("Local explanation (fold 4 sample)")
            i = int(st.number_input("Row", 0, len(shap) - 1, 0))
            row = shap.iloc[i]
            feats = [c for c in shap.columns if c not in ("series_id", "date", "horizon", "bias")]
            con = row[feats].astype(float).sort_values(key=np.abs, ascending=False).head(12)
            st.write(f"Series **{row.series_id}**, {pd.Timestamp(row.date).date()}, h = {row.horizon}; "
                     f"prediction = expm1(bias + Σφ) = {np.expm1(row.bias + row[feats].astype(float).sum()):.1f}")
            st.plotly_chart(go.Figure(go.Bar(x=con.values[::-1], y=con.index[::-1], orientation="h")).update_layout(height=400), width="stretch")

with tabs[5]:
    t = csv("tcn_per_fold.csv")
    d = jsn("tcn_decision.json")
    if t is not None and d is not None:
        st.dataframe(t.round(4), width="stretch")
        st.json(d)
        st.caption("The decision rule was fixed in docs/RESEARCH_DESIGN.md before training.")

with tabs[6]:
    f = csv("final_test.csv")
    if f is not None:
        st.dataframe(f.round(4), width="stretch")
        st.json(jsn("final_test_meta.json"))

with tabs[7]:
    if PUBLIC:
        st.info("Series-level views need Kaggle-derived data that cannot be redistributed. Run the pipeline locally.")
    else:
        fc = load_parquet("e2_forecasts.parquet")
        q = load_parquet("e4_quantiles.parquet")
        sid = st.selectbox("Series (store|family)", sorted(fc.series_id.unique()))
        fold = st.select_slider("Fold", options=sorted(fc.fold.unique()), value=int(fc.fold.max()))
        models = st.multiselect("Models", sorted(fc.model.unique()), default=["xgboost", "seasonal_ma_4w"])
        g = fc[(fc.series_id == sid) & (fc.fold == fold)]
        fig = go.Figure()
        a = g.drop_duplicates("date").sort_values("date")
        if q is not None:
            gq = q[(q.series_id == sid) & (q.fold == fold)].sort_values("date")
            fig.add_scatter(x=gq.date, y=gq.q90, line=dict(width=0), showlegend=False)
            fig.add_scatter(x=gq.date, y=gq.q10, fill="tonexty", line=dict(width=0), name="80% interval (XGB quantile)")
        fig.add_scatter(x=a.date, y=a.y, name="actual", line=dict(color="black", width=3))
        for m in models:
            gm = g[g.model == m].sort_values("date")
            fig.add_scatter(x=gm.date, y=gm.yhat, name=m, mode="lines+markers")
        fig.update_layout(height=440, yaxis_title="unit sales")
        st.plotly_chart(fig, width="stretch")
