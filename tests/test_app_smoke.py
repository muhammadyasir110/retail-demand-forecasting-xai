"""Headless smoke tests of the Streamlit app in both modes."""
import os
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1] / "app/streamlit_app.py"
REPORTS = Path(__file__).resolve().parents[1] / "reports/e2_overall.csv"


def _run(public: bool):
    from streamlit.testing.v1 import AppTest
    old = os.environ.get("RDF_PUBLIC_MODE")
    os.environ["RDF_PUBLIC_MODE"] = "1" if public else "0"
    try:
        return AppTest.from_file(str(APP), default_timeout=180).run()
    finally:
        if old is None:
            os.environ.pop("RDF_PUBLIC_MODE", None)
        else:
            os.environ["RDF_PUBLIC_MODE"] = old


@pytest.mark.skipif(not REPORTS.exists(), reason="needs generated reports/")
def test_public_mode_runs_without_exception():
    at = _run(public=True)
    assert not at.exception, at.exception
    assert any("Public mode" in c.value for c in at.caption)


@pytest.mark.skipif(not (REPORTS.parent.parent / "data/processed/e2_forecasts.parquet").exists(),
                    reason="needs locally generated Kaggle-derived forecasts")
def test_full_mode_runs_without_exception():
    at = _run(public=False)
    assert not at.exception, at.exception
