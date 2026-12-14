"""Point and probabilistic forecast accuracy metrics.

All functions take array-likes of equal length and ignore nothing silently:
NaNs raise, because a NaN in an evaluation set is a pipeline bug.

Definitions (y = actual, f = forecast, n = number of points):
    MAE   = (1/n) sum |y - f|
    RMSE  = sqrt((1/n) sum (y - f)^2)
    WAPE  = sum |y - f| / sum |y|
    RMSLE = sqrt((1/n) sum (log1p(f) - log1p(y))^2),  requires y, f >= 0
    MASE  = MAE / mean |y_t - y_{t-m}| over the in-sample history (Hyndman & Koehler, 2006)
    Pinball_tau(y, q) = mean( max(tau (y - q), (tau - 1)(y - q)) )   (Gneiting & Raftery, 2007)
    Coverage(lo, hi) = fraction of y with lo <= y <= hi
"""
from __future__ import annotations

import numpy as np


def _arr(*xs):
    out = [np.asarray(x, dtype=float) for x in xs]
    n = out[0].shape
    for a in out:
        if a.shape != n:
            raise ValueError(f"shape mismatch: {[a.shape for a in out]}")
        if np.isnan(a).any():
            raise ValueError("NaN in metric input")
    return out


def mae(y, f) -> float:
    y, f = _arr(y, f)
    return float(np.mean(np.abs(y - f)))


def rmse(y, f) -> float:
    y, f = _arr(y, f)
    return float(np.sqrt(np.mean((y - f) ** 2)))


def wape(y, f) -> float:
    y, f = _arr(y, f)
    denom = np.sum(np.abs(y))
    if denom == 0:
        return float("nan")
    return float(np.sum(np.abs(y - f)) / denom)


def rmsle(y, f) -> float:
    y, f = _arr(y, f)
    if (y < 0).any() or (f < 0).any():
        raise ValueError("RMSLE requires non-negative actuals and forecasts")
    return float(np.sqrt(np.mean((np.log1p(f) - np.log1p(y)) ** 2)))


def mase(y, f, y_train, m: int = 7) -> float:
    y, f = _arr(y, f)
    y_train = np.asarray(y_train, dtype=float)
    if len(y_train) <= m:
        raise ValueError("training history shorter than seasonal period")
    scale = np.mean(np.abs(y_train[m:] - y_train[:-m]))
    if scale == 0:
        return float("nan")
    return float(np.mean(np.abs(y - f)) / scale)


def pinball(y, q, tau: float) -> float:
    if not 0 < tau < 1:
        raise ValueError("tau must be in (0, 1)")
    y, q = _arr(y, q)
    d = y - q
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def coverage(y, lo, hi) -> float:
    y, lo, hi = _arr(y, lo, hi)
    if (lo > hi).any():
        raise ValueError("lower bound exceeds upper bound")
    return float(np.mean((y >= lo) & (y <= hi)))


def interval_width(lo, hi) -> float:
    lo, hi = _arr(lo, hi)
    return float(np.mean(hi - lo))


POINT_METRICS = {"MAE": mae, "RMSE": rmse, "WAPE": wape, "RMSLE": rmsle}


def point_report(y, f) -> dict:
    """All point metrics; RMSLE only when inputs are non-negative."""
    out = {}
    for name, fn in POINT_METRICS.items():
        try:
            out[name] = fn(y, f)
        except ValueError:
            out[name] = float("nan")
    return out
