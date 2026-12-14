# Explainable Machine Learning for Multi-Horizon Retail Demand Forecasting

**Status (2026-12-15):** E1–E6 and the single final-test evaluation are done; E7 (robustness), the ETS baseline, the Temporal CNN and the M5 replication are not. Full results: [reports/RESULTS.md](reports/RESULTS.md).

| Headline (generated in reports/) | XGBoost | Best baseline (seasonal MA, 4 weeks) |
|---|---|---|
| WAPE, 4-fold rolling-origin backtest | 0.123 ± 0.007 | 0.143 ± 0.010 |
| WAPE, untouched final test (2017-07-31 … 08-15) | 0.143 | 0.176 |
| 80% interval coverage, final test (quantile XGBoost) | 0.846 | — |

SHAP importance rankings are stable across folds (Spearman 0.98–0.99). Known failure cases include series with too little history, lumpy and erratic demand, and over-wide intervals.

- Research questions and methodology: [docs/RESEARCH_DESIGN.md](docs/RESEARCH_DESIGN.md)
- Data provenance, licence, download steps and data dictionary: [docs/DATASET.md](docs/DATASET.md)

## Layout
```
rdf/          library: data, features, validation, baselines, metrics, demand classes
scripts/      audit_data, run_baselines (E1), tune, train_backtest (E2/E6),
              quantile_shap_ablation (E3-E5), evaluate_final (once), export_forecasts_for_inventory, make_report
tests/        pytest suite, incl. a future-perturbation leakage test
docs/         research design, dataset documentation
app/          Streamlit app (Phase 8)
reports/      generated tables, figures, audit JSON
```

## Reproduce
```bash
pip install -r requirements.txt
python -m pytest              # unit tests
python scripts/audit_data.py  # after placing Kaggle files in data/raw/favorita/
python scripts/run_baselines.py && python scripts/tune.py && python scripts/train_backtest.py
python scripts/quantile_shap_ablation.py all
python scripts/make_report.py
streamlit run app/streamlit_app.py
```
Runtime on 2 CPU cores: about 2.5 hours for everything. The seed is 0 everywhere, and MLflow tracking goes to local `mlflow.db`.

## Limitations, citation, licence
See the research design (Section 8) and DATASET.md. Code licence: MIT (LICENSE). Raw data is not redistributed.
