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
