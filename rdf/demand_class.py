"""Demand-pattern classification (Syntetos, Boylan & Croston, 2005).

ADI  = average inter-demand interval (periods between non-zero demands)
CV^2 = squared coefficient of variation of the NON-ZERO demand sizes

Cut-offs ADI = 1.32 and CV^2 = 0.49:
    smooth       ADI <  1.32, CV^2 <  0.49
    erratic      ADI <  1.32, CV^2 >= 0.49
    intermittent ADI >= 1.32, CV^2 <  0.49
    lumpy        ADI >= 1.32, CV^2 >= 0.49
Series with fewer than 2 non-zero periods are labelled "insufficient".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ADI_CUT = 1.32
CV2_CUT = 0.49


def adi_cv2(y) -> tuple[float, float]:
    y = np.asarray(y, dtype=float)
    nz = y[y > 0]
    if len(nz) < 2:
        return float("nan"), float("nan")
    adi = len(y) / len(nz)
    cv2 = (nz.std(ddof=0) / nz.mean()) ** 2
    return float(adi), float(cv2)


def classify(adi: float, cv2: float) -> str:
    if np.isnan(adi) or np.isnan(cv2):
        return "insufficient"
    if adi < ADI_CUT:
        return "smooth" if cv2 < CV2_CUT else "erratic"
    return "intermittent" if cv2 < CV2_CUT else "lumpy"


def classify_panel(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sid, g in panel.sort_values("date").groupby("series_id"):
        a, c = adi_cv2(g["y"].to_numpy())
        rows.append({"series_id": sid, "adi": a, "cv2": c, "demand_class": classify(a, c)})
    return pd.DataFrame(rows)
