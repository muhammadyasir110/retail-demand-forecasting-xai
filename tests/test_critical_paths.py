"""v0.6 tests for paths not covered before: scoring (clipping, per-segment), panel classification,
TCN training (determinism, best-epoch restore on the inner validation split) and batched prediction."""
import numpy as np
import pandas as pd
import pytest
import torch

from rdf.demand_class import classify_panel
from rdf.evaluate import score, score_by
from rdf.metrics import wape
from rdf.tcn import H, PAST, predict_log, train_tcn


def test_score_clips_negative_forecasts_to_zero():
    df = pd.DataFrame({"y": [3.0, 0.0, 5.0], "yhat": [3.0, -2.0, 5.0]})
    assert score(df)["WAPE"] == pytest.approx(0.0)
    assert score(df)["WAPE"] == pytest.approx(wape(df.y.to_numpy(), np.clip(df.yhat.to_numpy(), 0, None)))


def test_score_by_reports_each_segment_and_counts():
    df = pd.DataFrame({"y": [10.0, 10.0, 4.0, 4.0], "yhat": [10.0, 10.0, 2.0, 6.0], "seg": ["a", "a", "b", "b"]})
    out = score_by(df, "seg").set_index("seg")
    assert out.loc["a", "WAPE"] == pytest.approx(0.0)
    assert out.loc["b", "WAPE"] == pytest.approx(0.5)
    assert out.n.tolist() == [2, 2]


def test_classify_panel_sorts_by_date_and_labels_every_series():
    p = pd.DataFrame({"series_id": ["s1"] * 6 + ["s2"] * 4,
                      "date": list(pd.date_range("2017-01-01", periods=6))[::-1] + list(pd.date_range("2017-01-01", periods=4)),
                      "y": [5, 5, 5, 5, 6, 5, 0, 0, 0, 3]})
    out = classify_panel(p).set_index("series_id")
    assert out.loc["s1", "demand_class"] == "smooth"
    assert out.loc["s2", "demand_class"] == "insufficient"


def _toy(n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"past": torch.randn(n, 5, PAST, generator=g), "future": torch.randn(n, 6, H, generator=g),
            "row": torch.arange(n) % 4, "y": torch.randn(n, H, generator=g)}


def test_train_tcn_is_deterministic_and_restores_best_inner_val_epoch():
    tr, va = _toy(64, 0), _toy(32, 1)
    fam, store = np.array([0, 1, 0, 1]), np.array([0, 0, 1, 1])
    m1, h1 = train_tcn(tr, fam, store, epochs=3, seed=7, val=va, batch=16, log=lambda *_: None)
    m2, h2 = train_tcn(tr, fam, store, epochs=3, seed=7, val=va, batch=16, log=lambda *_: None)
    assert [h["train_mse"] for h in h1] == pytest.approx([h["train_mse"] for h in h2])
    best = min(h["inner_val_mse"] for h in h1)
    vl = float(torch.nn.functional.mse_loss(predict_log(m1, va, torch.tensor(fam), torch.tensor(store)), va["y"]))
    assert vl == pytest.approx(best, rel=1e-5)


def test_predict_log_batching_does_not_change_output():
    tr = _toy(40, 2)
    fam, store = np.array([0, 1, 0, 1]), np.array([0, 0, 1, 1])
    m, _ = train_tcn(tr, fam, store, epochs=1, seed=0, batch=8, log=lambda *_: None)
    ft, st = torch.tensor(fam), torch.tensor(store)
    assert torch.allclose(predict_log(m, tr, ft, st, batch=7), predict_log(m, tr, ft, st, batch=4096), atol=1e-6)
