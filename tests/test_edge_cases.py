"""Edge cases, invalid inputs and a static final-test isolation check (v0.4 test audit)."""
import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rdf import metrics as M
from rdf.baselines import moving_average, seasonal_naive
from rdf.evaluate import join_actuals
from rdf.features import build_features
from rdf.stats import paired_wape_bootstrap
from rdf.validation import rolling_origin_folds

ROOT = Path(__file__).resolve().parents[1]


def test_metric_input_validation():
    with pytest.raises(ValueError):
        M.mae([1, 2], [1])  # shape mismatch
    with pytest.raises(ValueError):
        M.pinball([1], [1], 1.0)
    with pytest.raises(ValueError):
        M.coverage([1], [2], [1])  # lower above upper
    with pytest.raises(ValueError):
        M.mase([1], [1], [1, 2, 3], m=7)  # history shorter than the season
    assert np.isnan(M.wape([0, 0], [1, 1]))  # undefined, not zero or infinite
    assert np.isnan(M.point_report([-1, 2], [1, 2])["RMSLE"])  # RMSLE undefined for negatives


def test_fold_validation():
    with pytest.raises(ValueError):
        rolling_origin_folds("2017-07-30", 0, 16)
    with pytest.raises(ValueError):
        rolling_origin_folds("2017-07-30", 2, 0)
    f = rolling_origin_folds("2017-07-30", 3, 16, step=8)  # overlapping windows are allowed when asked for
    assert (f[1].val_start - f[0].val_start).days == 8


def _panel(n=20):
    d = pd.date_range("2020-01-01", periods=n)
    return pd.DataFrame({"series_id": "a", "date": d, "y": np.arange(n, dtype=float)})


def test_baseline_guards():
    p = _panel(5)
    with pytest.raises(ValueError):
        seasonal_naive(p, p.date.max(), 3, season=7)  # less than one season of history
    with pytest.raises(ValueError):
        moving_average(p, p.date.min() - pd.Timedelta(days=1), 3)  # no history at all


def test_feature_guards():
    Y = np.ones((2, 100))
    d = pd.date_range("2020-01-01", periods=100)
    with pytest.raises(ValueError):
        build_features(Y, d, [30], range(1, 4))  # fewer than 56 days of history
    with pytest.raises(ValueError):
        build_features(Y, d, [90], range(1, 17))  # targets beyond the data end


def test_join_actuals_refuses_missing_cells():
    p = _panel()
    fc = pd.DataFrame({"series_id": ["a"], "date": [pd.Timestamp("2030-01-01")], "yhat": [1.0]})
    with pytest.raises(ValueError):
        join_actuals(fc, p)


def test_bootstrap_refuses_misaligned_actuals():
    df = pd.DataFrame({"series_id": [1, 1], "date": [0, 0], "fold": [1, 1], "model": ["a", "b"], "y": [1.0, 2.0],
                       "yhat": [1.0, 1.0]})
    with pytest.raises(ValueError):
        paired_wape_bootstrap(df, "a", "b", n_boot=10)


def test_no_script_except_evaluate_final_uses_a_final_test_date():
    """Static isolation check: final-test dates (>= 2017-07-31) may appear as values only in
    scripts/evaluate_final.py. Dates in prose or docstrings are not values and are ignored."""
    bad = []
    for s in sorted((ROOT / "scripts").glob("*.py")):
        if s.name == "evaluate_final.py":
            continue
        for node in ast.walk(ast.parse(s.read_text())):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) \
                    and re.fullmatch(r"\d{4}-\d{2}-\d{2}", node.value) and node.value >= "2017-07-31":
                bad.append(f"{s.name}:{node.lineno}")
    assert not bad, bad


def test_final_test_script_is_locked_after_one_run():
    src = (ROOT / "scripts/evaluate_final.py").read_text()
    assert "LOCK.exists()" in src and "refusing to re-run" in src
    if (ROOT / "reports/final_test_meta.json").exists():
        assert (ROOT / "reports/final_test.csv").exists()


@pytest.mark.skipif(not (ROOT / "data/processed/supervised_dev.parquet").exists(), reason="needs the locally built development table")
def test_development_table_contains_no_final_test_targets():
    d = pd.read_parquet(ROOT / "data/processed/supervised_dev.parquet", columns=["target_date"])
    assert d.target_date.max() <= pd.Timestamp("2017-07-30")


def test_multiway_bootstrap_point_and_schemes():
    """v0.5: the multi-way bootstrap returns the exact paired WAPE difference as point estimate,
    its 'series' scheme agrees with the series bootstrap, and malformed ids are rejected."""
    import numpy as np
    import pandas as pd
    import pytest
    from rdf.stats import paired_wape_bootstrap, paired_wape_multiway_bootstrap
    rng = np.random.default_rng(1)
    rows = []
    for s in range(4):
        for f in range(5):
            for t in range(10):
                y = float(rng.integers(1, 50))
                rows += [{"series_id": f"{s}|F{f}", "date": f"2017-01-{t + 1:02d}", "fold": 1, "model": "a", "y": y, "yhat": y + rng.normal(0, 2)},
                         {"series_id": f"{s}|F{f}", "date": f"2017-01-{t + 1:02d}", "fold": 1, "model": "b", "y": y, "yhat": y + rng.normal(0, 6)}]
    df = pd.DataFrame(rows)
    a, b = df[df.model == "a"], df[df.model == "b"]
    exact = ((a.y - a.yhat.clip(lower=0)).abs().sum() - (b.y - b.yhat.clip(lower=0)).abs().sum()) / a.y.abs().sum()
    for sch in ("series", "store_family", "store_family_date"):
        r = paired_wape_multiway_bootstrap(df, "a", "b", scheme=sch, n_boot=300, seed=3)
        assert abs(r["dWAPE"] - exact) < 1e-12
        assert r["ci95_lo"] <= r["dWAPE"] <= r["ci95_hi"]
    s1 = paired_wape_multiway_bootstrap(df, "a", "b", scheme="series", n_boot=2000, seed=0)
    s2 = paired_wape_bootstrap(df, "a", "b", n_boot=2000, seed=0)
    assert abs(s1["ci95_lo"] - s2["ci95_lo"]) < 0.02 and abs(s1["ci95_hi"] - s2["ci95_hi"]) < 0.02
    with pytest.raises(ValueError):
        paired_wape_multiway_bootstrap(df.assign(series_id="nostore"), "a", "b")
    with pytest.raises(ValueError):
        paired_wape_multiway_bootstrap(df, "a", "b", scheme="weekly")
