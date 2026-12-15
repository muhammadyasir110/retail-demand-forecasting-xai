# Changelog

## v0.3.0 — 2026-12-15
### Added
- Baseline audit (`docs/AUDIT_2026-12-15.md`) and checkpoint tag `v0.2-baseline`.
- ETS(A,N,A) and ETS(A,Ad,A) baselines on the same rolling-origin folds (`scripts/run_ets.py`).
- E7 robustness: XGBoost seed sensitivity (seeds 0–2), two pre-specified stress folds (2016 earthquake, Christmas/New Year), segments by corrected demand class, history length and promotion status, and series-bootstrap CIs for paired WAPE differences (`scripts/e7_refits.py`, `scripts/e7_analysis.py`, `rdf/stats.py`).
- Conformal calibration study of the quantile intervals, including a Mondrian log-scale CQR variant (`scripts/conformal.py`).
- Temporal CNN with a decision rule fixed before training (`rdf/tcn.py`, `scripts/run_tcn.py`).
- Tests for data loading, holiday rules, feature-table assembly, model fit/predict determinism, TCN causality, the bootstrap and ETS fitting (`tests/test_pipeline.py`).
- `scripts/make_report_v03.py`; the v0.2 report is preserved in `reports/archive/`.
- MLflow logging for E7 and the TCN (local SQLite).

### Fixed
- Demand-class labels for segment analysis were computed from weekly-sampled values; they are now computed from daily history. Point forecasts and the overall metrics are unaffected; the v0.2 table is kept for traceability.
- `inventory_forecasts.npz` string arrays are saved as fixed-width unicode (loadable without pickle).
- Unused imports and dead lines removed.

### Not changed (by design)
- The final-test evaluation (locked, run once on 2026-12-15 01:05) and its report.

### Not done
- M5 replication: blocked on data access (Kaggle download by the owner).

## v0.2.0 — 2026-12-15
E1–E6 and the single final-test evaluation.

## v0.1.0 — 2026-12-14
Research design, data-independent core, unit tests.
