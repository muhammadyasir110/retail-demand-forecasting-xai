"""Score a forecast table against the panel: overall, per horizon, per segment."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics as M


def join_actuals(fc: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    out = fc.merge(panel[["series_id", "date", "y"]], on=["series_id", "date"], how="left")
    if out["y"].isna().any():
        raise ValueError("forecast dates without actuals")
    return out


def score(df: pd.DataFrame, yhat: str = "yhat") -> dict:
    f = np.clip(df[yhat].to_numpy(), 0, None)
    return M.point_report(df["y"].to_numpy(), f)


def score_by(df: pd.DataFrame, by: str, yhat: str = "yhat") -> pd.DataFrame:
    rows = []
    for k, g in df.groupby(by):
        r = score(g, yhat)
        r[by] = k
        r["n"] = len(g)
        rows.append(r)
    return pd.DataFrame(rows)
