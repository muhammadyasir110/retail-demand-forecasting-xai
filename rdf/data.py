"""Favorita (Kaggle "Store Sales - Time Series Forecasting") loading and auditing.

Raw files are NOT redistributed in this repository (Kaggle competition rules).
Place them in data/raw/favorita/ (see docs/DATASET.md).

Expected schema (verified against the files by `audit_raw` on first run; any
mismatch raises instead of being silently patched):
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED = {
    "train.csv": ["id", "date", "store_nbr", "family", "sales", "onpromotion"],
    "test.csv": ["id", "date", "store_nbr", "family", "onpromotion"],
    "stores.csv": ["store_nbr", "city", "state", "type", "cluster"],
    "oil.csv": ["date", "dcoilwtico"],
    "holidays_events.csv": ["date", "type", "locale", "locale_name", "description", "transferred"],
    "transactions.csv": ["date", "store_nbr", "transactions"],
}
REQUIRED = ["train.csv", "stores.csv", "oil.csv", "holidays_events.csv"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_raw(raw_dir: str | Path) -> dict:
    """Check presence, columns, row counts, date ranges, nulls and checksums."""
    raw_dir = Path(raw_dir)
    report = {"raw_dir": str(raw_dir), "files": {}}
    for name, cols in EXPECTED.items():
        p = raw_dir / name
        if not p.exists():
            if name in REQUIRED:
                raise FileNotFoundError(f"required file missing: {p}")
            report["files"][name] = {"present": False}
            continue
        df = pd.read_csv(p, low_memory=False)
        if list(df.columns) != cols:
            raise ValueError(f"{name}: columns {list(df.columns)} != expected {cols}")
        entry = {
            "present": True,
            "rows": int(len(df)),
            "sha256": sha256(p),
            "bytes": p.stat().st_size,
            "nulls": {c: int(v) for c, v in df.isna().sum().items() if v},
        }
        if "date" in df:
            d = pd.to_datetime(df["date"])
            entry["date_min"] = d.min().date().isoformat()
            entry["date_max"] = d.max().date().isoformat()
            entry["n_dates"] = int(d.nunique())
        if name == "train.csv":
            entry["n_stores"] = int(df["store_nbr"].nunique())
            entry["n_families"] = int(df["family"].nunique())
            entry["n_series"] = int(df.groupby(["store_nbr", "family"]).ngroups)
            entry["negative_sales"] = int((df["sales"] < 0).sum())
            entry["zero_sales_share"] = float((df["sales"] == 0).mean())
            entry["non_integer_sales_share"] = float((df["sales"] % 1 != 0).mean())
            full = pd.date_range(entry["date_min"], entry["date_max"], freq="D")
            missing = sorted(set(full.date) - set(d.dt.date.unique()))
            entry["missing_calendar_dates"] = [m.isoformat() for m in missing]
        report["files"][name] = entry
    return report


def load_panel(raw_dir: str | Path) -> pd.DataFrame:
    """Long panel: series_id, store_nbr, family, date, y, onpromotion.

    Calendar dates absent from train.csv (store-wide closures, e.g. 25 Dec) are
    re-inserted with y = 0 and flagged ``closed_day = 1`` so that lag
    arithmetic is position-correct. This is a documented imputation.
    """
    raw_dir = Path(raw_dir)
    tr = pd.read_csv(raw_dir / "train.csv", parse_dates=["date"])
    tr["series_id"] = tr["store_nbr"].astype(str) + "|" + tr["family"]
    full_dates = pd.date_range(tr["date"].min(), tr["date"].max(), freq="D")
    present = set(tr["date"].unique())
    keys = tr[["series_id", "store_nbr", "family"]].drop_duplicates()
    grid = keys.merge(pd.DataFrame({"date": full_dates}), how="cross")
    panel = grid.merge(
        tr[["series_id", "date", "sales", "onpromotion"]], on=["series_id", "date"], how="left"
    )
    panel["closed_day"] = (~panel["date"].isin(present)).astype(np.int8)
    panel["y"] = panel.pop("sales").fillna(0.0).astype(float)
    panel["onpromotion"] = panel["onpromotion"].fillna(0).astype(float)
    return panel.sort_values(["series_id", "date"]).reset_index(drop=True)


def holiday_flags(raw_dir: str | Path, stores: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Per (store_nbr, date) holiday indicators from holidays_events.csv.

    Rules (from the competition's data description; to be re-checked against
    the file): rows with transferred == True are not celebrated on that date;
    type 'Transfer' marks the day actually celebrated; 'Work Day' is a
    compensating working day (not a holiday). Locale decides scope:
    National -> all stores, Regional -> stores whose state matches,
    Local -> stores whose city matches.
    """
    h = pd.read_csv(Path(raw_dir) / "holidays_events.csv", parse_dates=["date"])
    h = h[(h["transferred"].astype(str).str.lower() != "true") & (h["type"] != "Work Day")]
    rows = []
    for _, s in stores.iterrows():
        m = (
            (h["locale"] == "National")
            | ((h["locale"] == "Regional") & (h["locale_name"] == s["state"]))
            | ((h["locale"] == "Local") & (h["locale_name"] == s["city"]))
        )
        hs = h[m]
        nat = set(hs.loc[hs["locale"] == "National", "date"])
        loc = set(hs.loc[hs["locale"] != "National", "date"])
        rows.append(
            pd.DataFrame(
                {
                    "store_nbr": s["store_nbr"],
                    "date": dates,
                    "hol_national": dates.isin(nat).astype(np.int8),
                    "hol_local": dates.isin(loc).astype(np.int8),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def save_audit(report: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, indent=2))
