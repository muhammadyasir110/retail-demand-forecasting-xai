"""Interactive forecasting explorer. Every number shown is read from files
written by the experiment scripts (reports/, data/processed/); nothing is
computed from hard-coded values. Run: streamlit run app/streamlit_app.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
P, R = ROOT / "data/processed", ROOT / "reports"
st.set_page_config(page_title="Multi-horizon demand forecasting (Favorita)", layout="wide")
st.title("Explainable multi-horizon retail demand forecasting")
st.caption("Corporación Favorita data (academic, non-commercial use). Development-fold backtest results; "
           "the final test window is reported separately in reports/.")


@st.cache_data
def load():
    fc = pd.read_parquet(P / "e2_forecasts.parquet")
    q = pd.read_parquet(P / "e4_quantiles.parquet") if (P / "e4_quantiles.parquet").exists() else None
    shap = pd.read_parquet(P / "e5_shap_fold4.parquet") if (P / "e5_shap_fold4.parquet").exists() else None
    shapX = pd.read_parquet(P / "e5_shap_fold4_X.parquet") if (P / "e5_shap_fold4_X.parquet").exists() else None
    return fc, q, shap, shapX


fc, q, shap, shapX = load()
tab1, tab2, tab3, tab4 = st.tabs(["Model comparison", "Series explorer", "Uncertainty", "SHAP explanations"])

with tab1:
    o = pd.read_csv(R / "e2_overall.csv", header=[0, 1], index_col=0)
    st.subheader("Backtest accuracy (mean ± std over 4 rolling-origin folds)")
    st.dataframe(o.round(4), use_container_width=True)
    h = pd.read_csv(R / "e2_by_horizon.csv")
    fig = go.Figure()
    for m, g in h.groupby("model"):
        fig.add_scatter(x=g.horizon, y=g.WAPE, mode="lines+markers", name=m)
    fig.update_layout(xaxis_title="Horizon (days)", yaxis_title="WAPE", height=380)
    st.plotly_chart(fig, use_container_width=True)
    seg = st.selectbox("Segment", ["demand_class", "store_type", "family"])
    d = pd.read_csv(R / f"e2_by_{seg}.csv").pivot(index=seg, columns="model", values="WAPE")
    st.dataframe(d.round(3), use_container_width=True)
    st.caption("WAPE = Σ|y−ŷ| / Σ|y|. Segments use only pre-backtest history to assign demand classes.")

with tab2:
    sid = st.selectbox("Series (store|family)", sorted(fc.series_id.unique()), index=0)
    fold = st.select_slider("Fold", options=sorted(fc.fold.unique()), value=int(fc.fold.max()))
    models = st.multiselect("Models", sorted(fc.model.unique()), default=["xgboost", "seasonal_ma_4w"])
    g = fc[(fc.series_id == sid) & (fc.fold == fold)]
    fig = go.Figure()
    a = g.drop_duplicates("date").sort_values("date")
    fig.add_scatter(x=a.date, y=a.y, name="actual", line=dict(color="black", width=3))
    for m in models:
        gm = g[g.model == m].sort_values("date")
        fig.add_scatter(x=gm.date, y=gm.yhat, name=m, mode="lines+markers")
    fig.update_layout(height=420, yaxis_title="unit sales")
    st.plotly_chart(fig, use_container_width=True)
    t = g.assign(abs_err=(g.y - g.yhat).abs()).groupby("model").abs_err.mean().rename("MAE (this series, fold)")
    st.dataframe(t.round(2))

with tab3:
    if q is None:
        st.info("Run scripts/quantile_shap_ablation.py e4 to generate quantile forecasts.")
    else:
        s = json.loads((R / "e4_summary.json").read_text())
        st.json(s)
        qb = pd.read_csv(R / "e4_quantile_by_horizon.csv").groupby("horizon")[["coverage80", "width80"]].mean()
        fig = go.Figure()
        fig.add_scatter(x=qb.index, y=qb.coverage80, name="empirical coverage")
        fig.add_hline(y=0.8, line_dash="dash", annotation_text="nominal 0.80")
        fig.update_layout(xaxis_title="Horizon", yaxis_title="Coverage of [q10, q90]", height=340)
        st.plotly_chart(fig, use_container_width=True)
        sid2 = st.selectbox("Series", sorted(q.series_id.unique()), key="q")
        f2 = st.select_slider("Fold ", options=sorted(q.fold.unique()), value=int(q.fold.max()))
        g = q[(q.series_id == sid2) & (q.fold == f2)].sort_values("date")
        fig = go.Figure()
        fig.add_scatter(x=g.date, y=g.q90, line=dict(width=0), showlegend=False)
        fig.add_scatter(x=g.date, y=g.q10, fill="tonexty", line=dict(width=0), name="80% interval")
        fig.add_scatter(x=g.date, y=g.q50, name="median")
        fig.add_scatter(x=g.date, y=g.y, name="actual", line=dict(color="black"))
        st.plotly_chart(fig, use_container_width=True)

with tab4:
    if shap is None:
        st.info("Run scripts/quantile_shap_ablation.py e5 to generate SHAP values.")
    else:
        st.warning("SHAP values describe how the fitted model uses its inputs (in log1p(sales) units). "
                   "They are predictive associations, not causal effects.")
        imp = pd.read_csv(R / "e5_shap_importance.csv", index_col=0)["mean_abs_shap"].head(20)[::-1]
        st.plotly_chart(go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h")).update_layout(
            height=520, xaxis_title="mean |SHAP| (log1p units), avg over folds"), use_container_width=True)
        st.json(json.loads((R / "e5_summary.json").read_text()))
        st.subheader("Local explanation (fold 4 sample)")
        i = st.number_input("Row in SHAP sample", 0, len(shap) - 1, 0)
        row = shap.iloc[int(i)]
        feats = [c for c in shap.columns if c not in ("series_id", "date", "horizon", "bias")]
        contrib = row[feats].astype(float).sort_values(key=np.abs, ascending=False).head(12)
        st.write(f"Series **{row.series_id}**, target date {pd.Timestamp(row.date).date()}, horizon {row.horizon}; "
                 f"prediction = expm1(bias + Σφ) = {np.expm1(row.bias + row[feats].astype(float).sum()):.1f}")
        st.plotly_chart(go.Figure(go.Bar(x=contrib.values[::-1], y=contrib.index[::-1], orientation="h")).update_layout(
            height=420, xaxis_title="SHAP contribution (log1p units)"), use_container_width=True)
        st.dataframe(shapX.iloc[[int(i)]][contrib.index.tolist()].T.rename(columns=lambda _: "feature value"))
