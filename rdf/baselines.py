"""Statistical baselines on a long-format panel [series_id, date, y].

Every baseline uses only history up to and including ``origin`` and returns
forecasts for origin+1 ... origin+horizon. Output columns:
    series_id, date, horizon (1..H), yhat
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _history(panel: pd.DataFrame, origin) -> pd.DataFrame:
    origin = pd.Timestamp(origin)
    h = panel[panel["date"] <= origin]
    if h.empty:
        raise ValueError("no history before origin")
    return h


def _future_frame(series_ids, origin, horizon: int) -> pd.DataFrame:
    origin = pd.Timestamp(origin)
    dates = pd.date_range(origin + pd.Timedelta(days=1), periods=horizon, freq="D")
    idx = pd.MultiIndex.from_product([series_ids, dates], names=["series_id", "date"])
    out = idx.to_frame(index=False)
    out["horizon"] = (out["date"] - origin).dt.days.astype(int)
    return out


def _wide(hist: pd.DataFrame) -> pd.DataFrame:
    """series x date matrix, missing days filled with 0 (Favorita has no sales rows on closed days)."""
    w = hist.pivot_table(index="series_id", columns="date", values="y", aggfunc="sum")
    full = pd.date_range(w.columns.min(), w.columns.max(), freq="D")
    return w.reindex(columns=full).fillna(0.0)


def seasonal_naive(panel: pd.DataFrame, origin, horizon: int, season: int = 7) -> pd.DataFrame:
    """yhat(origin + h) = y(origin + h - season * ceil(h / season))."""
    hist = _history(panel, origin)
    w = _wide(hist)
    if w.shape[1] < season:
        raise ValueError("history shorter than one season")
    last_season = w.iloc[:, -season:].to_numpy()  # columns: origin-season+1 .. origin
    out = _future_frame(w.index, origin, horizon)
    h = out["horizon"].to_numpy()
    col = (h - 1) % season
    row = pd.Index(w.index).get_indexer(out["series_id"])
    out["yhat"] = last_season[row, col]
    return out


def moving_average(panel: pd.DataFrame, origin, horizon: int, window: int = 28) -> pd.DataFrame:
    """Flat forecast equal to the mean of the last ``window`` days."""
    hist = _history(panel, origin)
    w = _wide(hist)
    mean = w.iloc[:, -window:].mean(axis=1)
    out = _future_frame(w.index, origin, horizon)
    out["yhat"] = mean.reindex(out["series_id"]).to_numpy()
    return out


def seasonal_moving_average(
    panel: pd.DataFrame, origin, horizon: int, weeks: int = 4, season: int = 7
) -> pd.DataFrame:
    """Mean of the same weekday over the last ``weeks`` seasons (day-of-week profile)."""
    hist = _history(panel, origin)
    w = _wide(hist)
    need = weeks * season
    block = w.iloc[:, -need:].to_numpy().reshape(len(w), weeks, season).mean(axis=1)
    out = _future_frame(w.index, origin, horizon)
    col = (out["horizon"].to_numpy() - 1) % season
    row = pd.Index(w.index).get_indexer(out["series_id"])
    out["yhat"] = block[row, col]
    return out


def empirical_quantiles_from_residuals(
    residuals: np.ndarray, point: np.ndarray, taus=(0.1, 0.5, 0.9), clip_zero: bool = True
) -> dict:
    """Add empirical residual quantiles to a point forecast (a simple, documented
    uncertainty baseline: assumes residuals are exchangeable across the window)."""
    out = {}
    for t in taus:
        q = point + np.quantile(residuals, t)
        out[t] = np.maximum(q, 0.0) if clip_zero else q
    return out


BASELINES = {
    "seasonal_naive_7": lambda p, o, h: seasonal_naive(p, o, h, 7),
    "moving_average_28": lambda p, o, h: moving_average(p, o, h, 28),
    "seasonal_ma_4w": lambda p, o, h: seasonal_moving_average(p, o, h, 4, 7),
}
