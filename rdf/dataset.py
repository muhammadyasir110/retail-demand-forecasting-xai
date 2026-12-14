"""Assemble wide matrices + static attributes for Favorita and build the
supervised (origin, horizon) table with rdf.features.build_features."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import holiday_flags, load_panel
from .features import build_features


def favorita_matrices(raw_dir) -> dict:
    raw_dir = Path(raw_dir)
    panel = load_panel(raw_dir)
    Y = panel.pivot(index="series_id", columns="date", values="y")
    sids, dates = Y.index, Y.columns
    promo = panel.pivot(index="series_id", columns="date", values="onpromotion").loc[sids, dates]
    closed = panel.pivot(index="series_id", columns="date", values="closed_day").loc[sids, dates]
    stores = pd.read_csv(raw_dir / "stores.csv")
    meta = pd.DataFrame({"series_id": sids})
    meta["store_nbr"] = meta["series_id"].str.split("|").str[0].astype(int)
    meta["family"] = meta["series_id"].str.split("|", n=1).str[1]
    meta = meta.merge(stores, on="store_nbr", how="left")

    hol = holiday_flags(raw_dir, stores, pd.DatetimeIndex(dates))
    known = {}
    for col in ("hol_national", "hol_local"):
        w = hol.pivot(index="store_nbr", columns="date", values=col)
        known[col] = w.loc[meta["store_nbr"]].to_numpy(dtype=np.float32)
    known["closed_day"] = closed.to_numpy(dtype=np.float32)

    oil = pd.read_csv(raw_dir / "oil.csv", parse_dates=["date"]).set_index("date")["dcoilwtico"]
    oil = oil.reindex(dates).ffill().bfill()  # ffill = past-only; bfill only for the first rows
    tx = pd.read_csv(raw_dir / "transactions.csv", parse_dates=["date"])
    txw = tx.pivot(index="store_nbr", columns="date", values="transactions").reindex(columns=dates).fillna(0.0)
    txw = txw.reindex(meta["store_nbr"]).fillna(0.0)
    past = {
        "oil": np.tile(oil.to_numpy(dtype=np.float32), (len(sids), 1)),
        "transactions": txw.to_numpy(dtype=np.float32),
    }
    static = meta[["store_nbr", "family", "city", "state", "type", "cluster"]].copy()
    for c in ("family", "city", "state", "type"):
        static[c] = static[c].astype("category").cat.codes.astype(np.int16)
    static = static.rename(columns={"type": "store_type"})
    return {
        "Y": Y.to_numpy(dtype=np.float32),
        "promo": promo.to_numpy(dtype=np.float32),
        "dates": pd.DatetimeIndex(dates),
        "series_ids": np.asarray(sids),
        "meta": meta,
        "static": static,
        "known": known,
        "past": past,
    }


def supervised_table(m: dict, origin_dates, horizons=range(1, 17), with_target=True) -> pd.DataFrame:
    idx = m["dates"].get_indexer(pd.DatetimeIndex(origin_dates))
    if (idx < 0).any():
        raise ValueError("origin date not in calendar")
    X = build_features(
        m["Y"], m["dates"], idx, list(horizons), promo=m["promo"], known_extra=m["known"],
        past_extra=m["past"], static=m["static"], with_target=with_target,
    )
    X["origin"] = m["dates"][X["origin_idx"].to_numpy()]
    X["target_date"] = m["dates"][np.minimum(X["target_idx"].to_numpy(), len(m["dates"]) - 1)]
    X["series_id"] = m["series_ids"][X["row"].to_numpy()]
    for c in X.columns:
        if X[c].dtype == np.float64:
            X[c] = X[c].astype(np.float32)
    return X


ID_COLS = ["row", "origin_idx", "target_idx", "origin", "target_date", "series_id", "y"]
