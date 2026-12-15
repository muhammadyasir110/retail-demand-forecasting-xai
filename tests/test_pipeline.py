"""Data loading, feature-table assembly, model fit/predict, statistics and TCN causality,
on tiny synthetic Favorita-format fixtures (no Kaggle data needed)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from rdf.data import audit_raw, holiday_flags, load_panel
from rdf.dataset import ID_COLS, favorita_matrices, supervised_table
from rdf.models import RF, XGB, RidgeModel, feature_columns, prepare
from rdf.stats import paired_wape_bootstrap
from rdf.tcn import TCN, make_windows

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def raw(tmp_path):
    rng = np.random.default_rng(0)
    dates = pd.date_range("2016-01-01", "2016-06-30", freq="D")
    dates = dates[dates != "2016-02-01"]  # a store-wide closure: missing date, as in Favorita
    rows, i = [], 0
    for d in dates:
        for st in (1, 2):
            for fam in ("A", "B"):
                rows.append((i, d.date().isoformat(), st, fam, float(rng.poisson(20 if fam == "A" else 2)), int(rng.integers(0, 3))))
                i += 1
    pd.DataFrame(rows, columns=["id", "date", "store_nbr", "family", "sales", "onpromotion"]).to_csv(tmp_path / "train.csv", index=False)
    pd.DataFrame({"store_nbr": [1, 2], "city": ["Quito", "Cuenca"], "state": ["Pichincha", "Azuay"],
                  "type": ["A", "B"], "cluster": [1, 2]}).to_csv(tmp_path / "stores.csv", index=False)
    pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "dcoilwtico": np.where(np.arange(len(dates)) % 5 == 0, np.nan, 40.0)}).to_csv(tmp_path / "oil.csv", index=False)
    pd.DataFrame({"date": ["2016-02-10", "2016-03-05", "2016-03-06", "2016-04-01"],
                  "type": ["Holiday", "Holiday", "Transfer", "Work Day"],
                  "locale": ["National", "Local", "Local", "National"],
                  "locale_name": ["Ecuador", "Quito", "Quito", "Ecuador"],
                  "description": ["x", "y", "y moved", "w"], "transferred": [False, True, False, False]}).to_csv(tmp_path / "holidays_events.csv", index=False)
    pd.DataFrame({"date": np.repeat(dates.strftime("%Y-%m-%d"), 2), "store_nbr": np.tile([1, 2], len(dates)),
                  "transactions": 100}).to_csv(tmp_path / "transactions.csv", index=False)
    return tmp_path


def test_audit_and_panel(raw):
    rep = audit_raw(raw)
    assert rep["files"]["train.csv"]["n_series"] == 4
    assert rep["files"]["train.csv"]["missing_calendar_dates"] == ["2016-02-01"]
    p = load_panel(raw)
    assert p.groupby("series_id").size().nunique() == 1  # rectangular after re-inserting the closure
    assert p.loc[p.date == "2016-02-01", "closed_day"].eq(1).all() and p.loc[p.date == "2016-02-01", "y"].eq(0).all()


def test_audit_rejects_wrong_columns(raw):
    pd.DataFrame({"a": [1]}).to_csv(raw / "stores.csv", index=False)
    with pytest.raises(ValueError):
        audit_raw(raw)


def test_holiday_rules(raw):
    stores = pd.read_csv(raw / "stores.csv")
    h = holiday_flags(raw, stores, pd.date_range("2016-01-01", "2016-06-30"))
    q = h[h.store_nbr == 1].set_index("date")
    c = h[h.store_nbr == 2].set_index("date")
    assert q.loc["2016-02-10", "hol_national"] == 1 and c.loc["2016-02-10", "hol_national"] == 1
    assert q.loc["2016-03-05", "hol_local"] == 0  # transferred away
    assert q.loc["2016-03-06", "hol_local"] == 1 and c.loc["2016-03-06", "hol_local"] == 0  # Quito only
    assert q.loc["2016-04-01", "hol_national"] == 0  # work day is not a holiday


def test_supervised_table_and_models(raw):
    m = favorita_matrices(raw)
    X = supervised_table(m, pd.date_range("2016-03-15", "2016-05-31", freq="7D"), range(1, 8))
    assert (X.target_date > X.origin).all() and set(X.horizon) == set(range(1, 8))
    assert not X[feature_columns(X)].isna().any().any()
    cols = feature_columns(X)
    assert not set(cols) & set(ID_COLS)
    Xp = prepare(X, cols)
    for mdl in (XGB(n_estimators=20), RF(n_estimators=10), RidgeModel()):
        p = mdl.fit(Xp, X.y.to_numpy()).predict(Xp)
        assert p.shape == (len(X),) and (p >= 0).all() and np.isfinite(p).all()
    a = XGB(n_estimators=20, seed=3).fit(Xp, X.y.to_numpy()).predict(Xp)
    b = XGB(n_estimators=20, seed=3).fit(Xp, X.y.to_numpy()).predict(Xp)
    assert np.allclose(a, b)  # deterministic given a seed


def test_tcn_is_causal_and_windows_end_at_origin(raw):
    m = favorita_matrices(raw)
    o = 100
    w1 = make_windows(m, np.array([o]))
    m2 = {**m, "Y": m["Y"].copy()}
    m2["Y"][:, o + 1:] = 1e6
    w2 = make_windows(m2, np.array([o]), with_target=False)
    assert torch.equal(w1["past"], w2["past"])
    net = TCN(n_family=2, n_store=2)
    torch.manual_seed(0)
    x = w1["past"].clone().requires_grad_(True)
    out = net.blocks(net.inp(x))  # causal conv: output at time t depends only on inputs <= t
    out[:, :, 20].sum().backward()
    assert x.grad[:, :, 21:].abs().sum() == 0


def test_paired_bootstrap_detects_known_difference():
    rng = np.random.default_rng(0)
    rows = []
    for s in range(60):
        for d in range(10):
            y = rng.poisson(20)
            rows += [{"series_id": s, "date": d, "fold": 1, "model": "good", "y": y, "yhat": y + rng.normal(0, 1)},
                     {"series_id": s, "date": d, "fold": 1, "model": "bad", "y": y, "yhat": y + rng.normal(0, 6)}]
    r = paired_wape_bootstrap(pd.DataFrame(rows), "good", "bad", n_boot=300)
    assert r["ci95_hi"] < 0 and r["ci95_lo"] < r["dWAPE"] < r["ci95_hi"]


def test_ets_fit_one_handles_zero_and_normal_series():
    spec = importlib.util.spec_from_file_location("run_ets", ROOT / "scripts/run_ets.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    f, st = mod.fit_one(np.zeros(364), "ets_ANA")
    assert st == "all_zero" and (f == 0).all()
    y = 10 + 5 * np.tile([0, 1, 2, 3, 2, 1, 0], 52)
    f, st = mod.fit_one(y.astype(float), "ets_ANA")
    assert len(f) == 16 and np.allclose(f[:7], y[-7:], rtol=0.15)
