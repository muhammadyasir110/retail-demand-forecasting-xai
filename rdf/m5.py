"""M5 (Walmart) secondary benchmark: loading, aggregation and matrices compatible with
rdf.dataset.supervised_table / rdf.features.build_features.

Files (Kaggle "M5 Forecasting - Accuracy", not redistributed): calendar.csv, sell_prices.csv,
sales_train_evaluation.csv (d_1 ... d_1941). Two levels are supported:
  store_dept : 10 stores x 7 departments = 70 aggregated series (unit sales summed)
  item_store : all items of ONE store (default CA_1, 3,049 series)
Known-in-advance covariates (as in the competition, where calendar and prices were supplied for the
forecast period): SNAP flag of the series' state, event flag, log sell price (item level) or mean
log price (aggregate level). Days before an item's first listed price are not "zero demand" but
"not yet sold"; they are kept as zeros and flagged by `listed` (known covariate).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

M5_FILES = {"calendar.csv": ["date", "wm_yr_wk", "weekday", "wday", "month", "year", "d", "event_name_1",
                             "event_type_1", "event_name_2", "event_type_2", "snap_CA", "snap_TX", "snap_WI"],
            "sell_prices.csv": ["store_id", "item_id", "wm_yr_wk", "sell_price"],
            "sales_train_evaluation.csv": ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def audit_m5(raw_dir) -> dict:
    raw = Path(raw_dir)
    rep = {}
    for name, cols in M5_FILES.items():
        p = raw / name
        if not p.exists():
            raise FileNotFoundError(p)
        head = pd.read_csv(p, nrows=5)
        missing = [c for c in cols if c not in head.columns]
        if missing:
            raise ValueError(f"{name}: missing columns {missing}")
        entry = {"bytes": p.stat().st_size, "sha256": sha256(p)}
        if name == "sales_train_evaluation.csv":
            d = [c for c in head.columns if c.startswith("d_")]
            entry["n_days"] = len(d)
            entry["last_day"] = d[-1]
            entry["n_series"] = int(sum(1 for _ in open(p)) - 1)
        rep[name] = entry
    return rep


def load_m5_matrices(raw_dir, level: str = "store_dept", store: str = "CA_1") -> dict:
    raw = Path(raw_dir)
    cal = pd.read_csv(raw / "calendar.csv", parse_dates=["date"])
    sales = pd.read_csv(raw / "sales_train_evaluation.csv")
    dcols = [c for c in sales.columns if c.startswith("d_")]
    cal = cal.set_index("d").loc[dcols].reset_index()
    dates = pd.DatetimeIndex(cal["date"])
    prices = pd.read_csv(raw / "sell_prices.csv")
    if level == "item_store":
        sales = sales[sales.store_id == store].reset_index(drop=True)
        prices = prices[prices.store_id == store]
    elif level != "store_dept":
        raise ValueError(level)
    # price matrix at item level (NaN before first listing)
    wk = cal["wm_yr_wk"].to_numpy()
    pw = prices.pivot_table(index=["store_id", "item_id"], columns="wm_yr_wk", values="sell_price")
    key = pd.MultiIndex.from_frame(sales[["store_id", "item_id"]])
    P = pw.reindex(key).reindex(columns=np.unique(wk)).to_numpy()
    col = np.searchsorted(np.unique(wk), wk)
    price_daily = P[:, col]  # [items, T]
    listed = ~np.isnan(price_daily)
    Yi = sales[dcols].to_numpy(dtype=np.float32)
    logp = np.log(np.where(listed, price_daily, np.nan))
    if level == "store_dept":
        grp = sales.groupby(["store_id", "dept_id"]).indices
        keys = sorted(grp)
        Y = np.stack([Yi[grp[k]].sum(0) for k in keys]).astype(np.float32)
        lp = np.stack([np.nanmean(np.where(listed[grp[k]], logp[grp[k]], np.nan), axis=0) for k in keys])
        lst = np.stack([listed[grp[k]].mean(0) for k in keys])
        meta = pd.DataFrame(keys, columns=["store_id", "dept_id"])
        meta["state_id"] = meta.store_id.str[:2]
        meta["cat_id"] = meta.dept_id.str.rsplit("_", n=1).str[0]
        sids = (meta.store_id + "|" + meta.dept_id).to_numpy()
    else:
        Y, lp, lst = Yi, logp, listed.astype(np.float32)
        meta = sales[["store_id", "dept_id", "cat_id", "state_id", "item_id"]].copy()
        sids = sales["id"].to_numpy()
    lp = np.where(np.isnan(lp), np.nanmean(lp), lp).astype(np.float32)  # unlisted days: neutral price
    snap = np.stack([cal[f"snap_{s}"].to_numpy() for s in meta.state_id]).astype(np.float32)
    event = np.broadcast_to(cal["event_name_1"].notna().to_numpy().astype(np.float32), Y.shape).copy()
    static = pd.DataFrame({c: meta[c].astype("category").cat.codes.astype(np.int16)
                           for c in ("store_id", "dept_id", "cat_id", "state_id")})
    if "item_id" in meta:
        static["item_code"] = meta["item_id"].astype("category").cat.codes.astype(np.int32)
    return {"Y": Y, "promo": None, "dates": dates, "series_ids": np.asarray(sids, dtype=str), "meta": meta,
            "static": static, "known": {"snap": snap, "event": event, "log_price": lp, "listed": lst.astype(np.float32)},
            "past": {}, "d_cols": dcols}
