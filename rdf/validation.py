"""Leakage-free temporal validation.

Design (see docs/RESEARCH_DESIGN.md, Section 4):

    |-------- development period --------|-- gap --|--- final test (untouched) ---|
    |  fold 1: train ... | val (H days)   |
    |  fold 2: train ........ | val       |
    |  fold k: train ............... | val|

* Rolling-origin (expanding window) backtesting inside the development period,
  following the out-of-sample evaluation practice discussed by Tashman (2000)
  and Bergmeir & Benitez (2012).
* The final test window is fixed in advance, sits after everything else, and is
  touched exactly once, by scripts/evaluate_final.py.
* No random splitting of time-ordered observations anywhere.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Fold:
    fold: int
    train_end: pd.Timestamp  # last date usable for fitting (inclusive)
    val_start: pd.Timestamp  # first forecast target date (inclusive)
    val_end: pd.Timestamp  # last forecast target date (inclusive)

    def as_dict(self) -> dict:
        return {
            "fold": self.fold,
            "train_end": self.train_end.date().isoformat(),
            "val_start": self.val_start.date().isoformat(),
            "val_end": self.val_end.date().isoformat(),
        }


def rolling_origin_folds(
    last_dev_date,
    n_folds: int,
    horizon: int,
    step: int | None = None,
) -> list[Fold]:
    """Expanding-window folds ending at ``last_dev_date``.

    Fold k (k = n_folds is the latest) forecasts ``horizon`` days starting the
    day after its origin. Origins are ``step`` days apart (default = horizon,
    i.e. non-overlapping validation windows).
    """
    if n_folds < 1 or horizon < 1:
        raise ValueError("n_folds and horizon must be >= 1")
    step = horizon if step is None else step
    last = pd.Timestamp(last_dev_date)
    folds = []
    for i in range(n_folds):
        back = (n_folds - 1 - i) * step
        val_end = last - pd.Timedelta(days=back)
        val_start = val_end - pd.Timedelta(days=horizon - 1)
        train_end = val_start - pd.Timedelta(days=1)
        folds.append(Fold(i + 1, train_end, val_start, val_end))
    return folds


def final_test_window(last_date, horizon: int) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """Return (dev_end, test_start, test_end) where test = last ``horizon`` days."""
    last = pd.Timestamp(last_date)
    test_start = last - pd.Timedelta(days=horizon - 1)
    return test_start - pd.Timedelta(days=1), test_start, last


def assert_no_leakage(train_dates, target_dates) -> None:
    """Raise if any training date is on or after the earliest target date."""
    tr = pd.to_datetime(pd.Series(train_dates))
    tg = pd.to_datetime(pd.Series(target_dates))
    if len(tr) and len(tg) and tr.max() >= tg.min():
        raise AssertionError(
            f"temporal leakage: train max {tr.max().date()} >= target min {tg.min().date()}"
        )
