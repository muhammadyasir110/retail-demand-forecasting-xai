# Explainable Machine Learning for Multi-Horizon Retail Demand Forecasting

**Status: work in progress — no results yet.** Research design is frozen and the data-independent core (metrics, leakage-free validation, baselines, features, demand classification) is implemented and unit-tested. No model has been trained on real data; no numbers in this repository should be read as findings until `reports/` contains them.

- Research questions and methodology: [docs/RESEARCH_DESIGN.md](docs/RESEARCH_DESIGN.md)
- Data provenance, licence, download steps and data dictionary: [docs/DATASET.md](docs/DATASET.md)

## Layout
```
rdf/          library: data, features, validation, baselines, metrics, demand classes
scripts/      audit_data.py (more: train, backtest, evaluate_final)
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
```

## Limitations, citation, licence
See the research design (Section 8) and DATASET.md. Code licence: MIT (to be added). Raw data is not redistributed.
