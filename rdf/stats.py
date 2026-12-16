"""Resampling statistics for paired forecast comparisons.

Series-level (cluster) bootstrap: the unit of resampling is a whole series, so
the serial dependence of errors within a series and across horizons is kept
intact. Errors of different series on the same dates are still correlated
(common shocks), which a series bootstrap does not capture; intervals are
therefore described as approximate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def wape_from_sums(abs_err: np.ndarray, abs_y: np.ndarray) -> float:
    return float(abs_err.sum() / abs_y.sum())


def paired_wape_bootstrap(df: pd.DataFrame, model_a: str, model_b: str, n_boot: int = 2000,
                          seed: int = 0, by: str = "series_id") -> dict:
    """CI for WAPE(a) - WAPE(b) on identical cells, resampling series with replacement.

    df: long table with columns series_id, date, model, yhat, y (any folds pooled).
    """
    a = df[df.model == model_a].set_index([by, "date", "fold"]).sort_index()
    b = df[df.model == model_b].set_index([by, "date", "fold"]).sort_index()
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    if not np.allclose(a.y.to_numpy(), b.y.to_numpy()):
        raise ValueError("actuals differ between models: cells are not aligned")
    g = pd.DataFrame({"s": a.index.get_level_values(0),
                      "ea": (a.y - a.yhat.clip(lower=0)).abs().to_numpy(),
                      "eb": (b.y - b.yhat.clip(lower=0)).abs().to_numpy(),
                      "ay": a.y.abs().to_numpy()}).groupby("s").sum()
    ea, eb, ay = g.ea.to_numpy(), g.eb.to_numpy(), g.ay.to_numpy()
    point = ea.sum() / ay.sum() - eb.sum() / ay.sum()
    rng = np.random.default_rng(seed)
    n = len(g)
    idx = rng.integers(0, n, size=(n_boot, n))
    d = ea[idx].sum(1) / ay[idx].sum(1) - eb[idx].sum(1) / ay[idx].sum(1)
    lo, hi = np.quantile(d, [0.025, 0.975])
    return {"model_a": model_a, "model_b": model_b, "dWAPE": float(point), "ci95_lo": float(lo),
            "ci95_hi": float(hi), "n_series": int(n), "n_boot": n_boot,
            "share_boot_a_better": float((d < 0).mean())}


def paired_wape_multiway_bootstrap(df: pd.DataFrame, model_a: str, model_b: str, scheme: str = "store_family_date",
                                   n_boot: int = 2000, seed: int = 0) -> dict:
    """Dependence-aware CI for WAPE(a) - WAPE(b) (v0.5).

    Series ids are "store|family". Cells (store, family, date) receive product weights
    w_store * w_family * w_date, each drawn as multinomial counts of a resample with replacement
    of the stores, families or dates ("pigeonhole" bootstrap, Owen 2007). Schemes:
      series             one weight per series (equivalent to `paired_wape_bootstrap`)
      store_family       crossed store and family clusters
      store_family_date  crossed store, family and date clusters (dates of all folds pooled)
    The product-weight bootstrap is conservative when a dimension carries little dependence.
    """
    if scheme not in ("series", "store_family", "store_family_date"):
        raise ValueError(f"unknown scheme {scheme}")
    a = df[df.model == model_a].set_index(["series_id", "date", "fold"]).sort_index()
    b = df[df.model == model_b].set_index(["series_id", "date", "fold"]).sort_index()
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    if not np.allclose(a.y.to_numpy(), b.y.to_numpy()):
        raise ValueError("actuals differ between models: cells are not aligned")
    sid = a.index.get_level_values(0).astype(str)
    parts = sid.str.split("|", n=1)
    if not all(len(p) == 2 for p in parts):
        raise ValueError("series_id must have the form 'store|family'")
    st_u, st_i = np.unique([p[0] for p in parts], return_inverse=True)
    fa_u, fa_i = np.unique([p[1] for p in parts], return_inverse=True)
    se_u, se_i = np.unique(sid, return_inverse=True)
    dt_u, dt_i = np.unique(a.index.get_level_values(1).astype(str), return_inverse=True)
    ea = (a.y - a.yhat.clip(lower=0)).abs().to_numpy()
    eb = (b.y - b.yhat.clip(lower=0)).abs().to_numpy()
    ay = a.y.abs().to_numpy()
    shape = (len(st_u), len(fa_u), len(dt_u))
    cube = [np.zeros(shape) for _ in range(3)]
    for c, v in zip(cube, (ea, eb, ay)):
        np.add.at(c, (st_i, fa_i, dt_i), v)
    point = (ea.sum() - eb.sum()) / ay.sum()
    rng = np.random.default_rng(seed)
    d = np.empty(n_boot)
    if scheme == "series":
        g = [np.bincount(se_i, weights=v, minlength=len(se_u)) for v in (ea, eb, ay)]
    for r in range(n_boot):
        if scheme == "series":
            w = np.bincount(rng.integers(0, len(se_u), len(se_u)), minlength=len(se_u))
            sa, sb, sy = (x @ w for x in g)
        else:
            ws = np.bincount(rng.integers(0, shape[0], shape[0]), minlength=shape[0]).astype(float)
            wf = np.bincount(rng.integers(0, shape[1], shape[1]), minlength=shape[1]).astype(float)
            wd = (np.bincount(rng.integers(0, shape[2], shape[2]), minlength=shape[2]).astype(float)
                  if scheme == "store_family_date" else np.ones(shape[2]))
            sa, sb, sy = (np.einsum("ijk,i,j,k->", c, ws, wf, wd) for c in cube)
        d[r] = (sa - sb) / sy if sy > 0 else np.nan
    d = d[~np.isnan(d)]
    lo, hi = np.quantile(d, [0.025, 0.975])
    return {"model_a": model_a, "model_b": model_b, "scheme": scheme, "dWAPE": float(point), "ci95_lo": float(lo),
            "ci95_hi": float(hi), "n_stores": shape[0], "n_families": shape[1], "n_dates": shape[2],
            "n_boot": int(len(d)), "share_boot_a_better": float((d < 0).mean())}
