import numpy as np
import pandas as pd
import pytest

from rdf import metrics as M
from rdf.baselines import moving_average, seasonal_moving_average, seasonal_naive
from rdf.demand_class import adi_cv2, classify
from rdf.features import build_features
from rdf.validation import assert_no_leakage, final_test_window, rolling_origin_folds


# ---------- metrics: hand-computed values ----------
def test_point_metrics_hand_values():
    y = [1, 2, 3, 4]
    f = [2, 2, 2, 2]
    assert M.mae(y, f) == pytest.approx(1.0)
    assert M.rmse(y, f) == pytest.approx(np.sqrt(1.5))
    assert M.wape(y, f) == pytest.approx(4 / 10)
    assert M.rmsle([0, 0], [0, 0]) == 0


def test_pinball_is_half_mae_at_median():
    rng = np.random.default_rng(0)
    y, q = rng.normal(size=100), rng.normal(size=100)
    assert M.pinball(y, q, 0.5) == pytest.approx(0.5 * M.mae(y, q))


def test_pinball_asymmetry():
    # under-forecast by 1 costs tau, over-forecast by 1 costs 1 - tau
    assert M.pinball([1], [0], 0.9) == pytest.approx(0.9)
    assert M.pinball([0], [1], 0.9) == pytest.approx(0.1)


def test_coverage_and_errors():
    assert M.coverage([1, 5, 10], [0, 0, 0], [2, 6, 9]) == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        M.mae([1, np.nan], [1, 1])
    with pytest.raises(ValueError):
        M.rmsle([-1], [1])


def test_mase_seasonal():
    ytr = np.tile([1, 2, 3, 4, 5, 6, 7], 3).astype(float) + np.arange(21) * 0.0
    ytr[7:] += 1  # seasonal diff of 1 at every point after the first season
    assert M.mase([10], [9], ytr, m=7) == pytest.approx(1 / np.mean(np.abs(ytr[7:] - ytr[:-7])))


# ---------- validation ----------
def test_rolling_folds_are_ordered_and_disjoint():
    folds = rolling_origin_folds("2017-07-31", n_folds=4, horizon=16)
    assert folds[-1].val_end == pd.Timestamp("2017-07-31")
    for a, b in zip(folds, folds[1:]):
        assert a.val_end < b.val_start
    for f in folds:
        assert f.train_end < f.val_start
        assert (f.val_end - f.val_start).days == 15


def test_final_test_window():
    dev_end, ts, te = final_test_window("2017-08-15", 16)
    assert ts == pd.Timestamp("2017-07-31") and te == pd.Timestamp("2017-08-15")
    assert dev_end == pd.Timestamp("2017-07-30")


def test_leakage_guard():
    with pytest.raises(AssertionError):
        assert_no_leakage(["2017-01-05"], ["2017-01-05"])
    assert_no_leakage(["2017-01-04"], ["2017-01-05"])


# ---------- baselines ----------
def _panel(n_days=70, n_series=2, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n_days, freq="D")
    rows = []
    for s in range(n_series):
        prof = rng.integers(1, 20, size=7)
        for i, d in enumerate(dates):
            rows.append({"series_id": f"s{s}", "date": d, "y": float(prof[i % 7])})
    return pd.DataFrame(rows)


def test_seasonal_naive_exact_on_periodic_series():
    p = _panel()
    origin = p["date"].max() - pd.Timedelta(days=14)
    fc = seasonal_naive(p, origin, horizon=14)
    merged = fc.merge(p, on=["series_id", "date"])
    assert np.allclose(merged["yhat"], merged["y"])
    assert set(fc["horizon"]) == set(range(1, 15))


def test_seasonal_ma_exact_on_periodic_series():
    p = _panel()
    origin = p["date"].max() - pd.Timedelta(days=10)
    fc = seasonal_moving_average(p, origin, horizon=10)
    merged = fc.merge(p, on=["series_id", "date"])
    assert np.allclose(merged["yhat"], merged["y"])


def test_baselines_ignore_future():
    p = _panel()
    origin = p["date"].min() + pd.Timedelta(days=40)
    a = moving_average(p, origin, 7)
    p2 = p.copy()
    p2.loc[p2["date"] > origin, "y"] = 1e6
    b = moving_average(p2, origin, 7)
    assert np.allclose(a["yhat"], b["yhat"])


# ---------- demand classes ----------
def test_demand_classes():
    assert classify(*adi_cv2([5, 5, 5, 5, 6, 5])) == "smooth"
    assert classify(*adi_cv2([1, 50, 1, 60, 2, 1])) == "erratic"
    assert classify(*adi_cv2([0, 0, 5, 0, 0, 5, 0, 6])) == "intermittent"
    assert classify(*adi_cv2([0, 0, 1, 0, 0, 90, 0, 2])) == "lumpy"
    assert classify(*adi_cv2([0, 0, 0, 3])) == "insufficient"


# ---------- features: the core leakage test ----------
def test_features_no_future_dependence():
    rng = np.random.default_rng(1)
    S, T = 5, 120
    Y = rng.poisson(10, size=(S, T)).astype(float)
    promo = rng.integers(0, 3, size=(S, T)).astype(float)
    dates = pd.date_range("2021-01-01", periods=T, freq="D")
    o = 80
    X1 = build_features(Y, dates, [o], range(1, 17), promo=promo, with_target=False)
    Y2 = Y.copy()
    Y2[:, o + 1 :] = -999.0  # destroy the future
    X2 = build_features(Y2, dates, [o], range(1, 17), promo=promo, with_target=False)
    pd.testing.assert_frame_equal(X1, X2)


def test_same_dow_lag_is_correct_weekday_and_past():
    S, T = 1, 100
    Y = np.arange(T, dtype=float)[None, :]  # y_t = t
    dates = pd.date_range("2021-01-01", periods=T, freq="D")
    o = 70
    X = build_features(Y, dates, [o], range(1, 17))
    for _, r in X.iterrows():
        t = int(r["target_idx"])
        lag = int(r["sdw_lag_1"])
        assert lag <= o and (t - lag) % 7 == 0 and t - lag <= 21
