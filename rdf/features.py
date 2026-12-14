"""Leakage-free supervised features for direct multi-horizon forecasting.

Formulation. Let o be a forecast origin (the last date whose demand is known)
and h in {1, ..., H}. One global model learns

    y_{i, o+h} = F( x_i^{static}, x_{i,o}^{past}, x_{i,o+h}^{known}, h ) + e

where
    x^{past}  uses only y_{i,t}, t <= o           (lags, rolling stats)
    x^{known} uses covariates fixed in advance for o+h (calendar, holiday,
              planned promotion) -- an explicit, documented assumption
    x^{static} store / product attributes.

Every past-derived column is computed from the matrix Y[:, :o+1]; the unit test
`test_features_no_future_dependence` perturbs Y after o and asserts the
features do not change.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ROLL_WINDOWS = (7, 14, 28, 56)
RECENT_LAGS = range(0, 7)  # y at o, o-1, ..., o-6
SAME_DOW_LAGS = 4  # last 4 same-weekday values available at o


def _rolling(Y: np.ndarray, o: int, w: int, fn) -> np.ndarray:
    lo = max(0, o - w + 1)
    return fn(Y[:, lo : o + 1], axis=1)


def build_features(
    Y: np.ndarray,
    dates: pd.DatetimeIndex,
    origins_idx,
    horizons,
    promo: np.ndarray | None = None,
    known_extra: dict[str, np.ndarray] | None = None,
    past_extra: dict[str, np.ndarray] | None = None,
    static: pd.DataFrame | None = None,
    with_target: bool = True,
) -> pd.DataFrame:
    """Build the design matrix.

    Y        : [S, T] demand matrix aligned with ``dates``.
    promo    : [S, T] planned promotion counts (known-in-advance assumption).
    known_extra: name -> [S, T] covariates known for the target date.
    past_extra : name -> [S, T] covariates observed only up to the origin
                 (e.g. transactions, oil); used at the origin, never at target.
    static   : DataFrame with S rows (same order as Y), numeric/categorical codes.
    """
    S, T = Y.shape
    known_extra = known_extra or {}
    past_extra = past_extra or {}
    blocks = []
    max_h = max(horizons)
    for o in origins_idx:
        if o < max(ROLL_WINDOWS):
            raise ValueError(f"origin index {o} leaves fewer than {max(ROLL_WINDOWS)} days of history")
        if with_target and o + max_h >= T:
            raise ValueError("origin + horizon beyond data end")
        past = {}
        for k in RECENT_LAGS:
            past[f"lag_{k}"] = Y[:, o - k]
        for w in ROLL_WINDOWS:
            past[f"rmean_{w}"] = _rolling(Y, o, w, np.mean)
        past["rstd_28"] = _rolling(Y, o, 28, np.std)
        past["zero_frac_28"] = _rolling(Y == 0, o, 28, np.mean)
        past["rmax_28"] = _rolling(Y, o, 28, np.max)
        if promo is not None:
            past["promo_rmean_28"] = _rolling(promo, o, 28, np.mean)
        for name, M in past_extra.items():
            past[f"{name}_o"] = M[:, o]
            past[f"{name}_rmean_7"] = _rolling(M, o, 7, np.mean)
        for h in horizons:
            t = o + h
            feat = dict(past)
            feat["horizon"] = np.full(S, h, dtype=np.int16)
            # same weekday as target, most recent values that are <= o
            j0 = int(np.ceil(h / 7))
            for m in range(SAME_DOW_LAGS):
                feat[f"sdw_lag_{m + 1}"] = Y[:, t - 7 * (j0 + m)]
            td = dates[t] if t < T else dates[-1] + pd.Timedelta(days=t - T + 1)
            feat["dow"] = np.full(S, td.dayofweek, dtype=np.int8)
            feat["dom"] = np.full(S, td.day, dtype=np.int8)
            feat["month"] = np.full(S, td.month, dtype=np.int8)
            feat["woy"] = np.full(S, int(td.isocalendar().week), dtype=np.int8)
            feat["is_month_end"] = np.full(S, int(td.is_month_end), dtype=np.int8)
            feat["is_payday"] = np.full(S, int(td.day == 15 or td.is_month_end), dtype=np.int8)
            if promo is not None and t < T:
                feat["promo_t"] = promo[:, t]
                feat["promo_window"] = promo[:, o + 1 : t + 1].sum(axis=1)
            for name, M in known_extra.items():
                if t < T:
                    feat[name] = M[:, t]
            df = pd.DataFrame(feat)
            df["row"] = np.arange(S)
            df["origin_idx"] = o
            df["target_idx"] = t
            if with_target:
                df["y"] = Y[:, t]
            blocks.append(df)
    X = pd.concat(blocks, ignore_index=True)
    if static is not None:
        st = static.reset_index(drop=True).copy()
        st["row"] = np.arange(len(st))
        X = X.merge(st, on="row", how="left")
    return X


def feature_groups(columns) -> dict[str, list[str]]:
    """Grouping used for ablation (RQ2)."""
    cols = list(columns)
    g = {
        "calendar": [c for c in cols if c in {"dow", "dom", "month", "woy", "is_month_end", "is_payday"}],
        "holiday": [c for c in cols if c.startswith("hol_")],
        "promotion": [c for c in cols if c.startswith("promo")],
        "store": [c for c in cols if c in {"store_nbr", "store_type", "cluster", "city", "state"}],
        "product": [c for c in cols if c in {"family"}],
        "lags": [c for c in cols if c.startswith(("lag_", "sdw_lag_", "rmean_", "rstd_", "zero_frac", "rmax_"))],
        "macro_traffic": [c for c in cols if c.startswith(("oil", "transactions"))],
    }
    return {k: v for k, v in g.items() if v}
