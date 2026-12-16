# Changelog

## v0.6.0 — 2026-12-16 (tests and documentation)
- New `tests/test_critical_paths.py` (5 tests): forecast clipping in scoring, per-segment scoring, panel demand classification, deterministic TCN training with best-epoch restore on the inner validation split, batch-invariant TCN prediction. Tests 36 → 41; line coverage of `rdf/` 88% → 96% (author-side measurement).
- README results table: sparse-series row added (65 "insufficient" series, XGBoost ΔWAPE +1.44 vs seasonal MA; descriptive, already claim 8).
- M5 access re-checked: still blocked by the Kaggle competition rules, which only the owner can accept. No M5 result exists.
- Release v0.5.5 published on GitHub (owner-authorised web release, 2026-12-16). No research result changed.

## v0.5.5 — 2026-12-16 (rights correction)
- **Licence corrected at the owner's instruction.** The MIT `LICENSE` file is removed from the current tree; the owner's position is *publicly viewable — all rights reserved — no general reuse permission granted* (`NOTICE.md`). The README rights section and `CITATION.cff` were updated accordingly.
- The MIT licence file was introduced in commit `cf7b677` (15 December 2026) without an explicit licence choice by the owner, and it is present in every later commit up to v0.5.4. Those commits remain in the public history (no history rewrite, no force push). This change applies from this commit onward and does not claim to withdraw permissions already granted under the MIT licence for copies of earlier versions.
- The v0.5.4 entry below ("MIT for the code only") is superseded by this entry and kept as a record.
- No research code, results, findings or titles changed.
- Version identifiers synchronised to v0.5.5 (README, CLAIMS, COMPLETION_GATES, CITATION `version: 0.5.5`).

## v0.5.4 — 2026-12-16
- Repository made **public** (owner-authorised) after the full-history audit; public access verified from an unauthenticated session. Release tags remain local (tag push refused by the publishing session's network policy).
- Licence decision recorded: MIT for the code only (in place since 2026-12-15); data excluded.

## v0.5.3 — 2026-12-16
- README: results at a glance (copied from `docs/CLAIMS.md`), contribution statement, reviewer guide; licence clarified as covering code only (not data).
- Claims register extended (stress periods / periodic review and lead-time misspecification); status "complete within stated scope; independent validation pending".
- Prepared for public visibility after a full-history security and licensing audit (no credentials, private paths or Kaggle data in any commit).

## v0.5.2 — 2026-12-16
- Published to https://github.com/muhammadyasir110/retail-demand-forecasting-xai as a **private** repository (branch `main`, full history). Tags are local only (tag push refused by the publishing session's network policy).
- Documentation synchronised with the published state (completion gate H; M5 described as pending).

## v0.5.0 — 2026-12-16
v0.4 was never released separately; its changes (below the v0.5 entries) ship in this release.
### Changed (correction)
- **Dependence-aware intervals (E8).** The E7 series bootstrap ignored correlation within stores, within families and on shared dates. `rdf.stats.paired_wape_multiway_bootstrap` resamples crossed store, family and date clusters; `scripts/e8_dependence_bootstrap.py` re-scores the unchanged forecasts. XGBoost vs the seasonal MA (pooled development and final test), vs ETS and vs Random Forest remain clearly better. Withdrawn as inferential claims: single-fold differences, XGBoost better on erratic series, Random Forest better than the seasonal MA, ETS worse than the seasonal MA (point estimates unchanged). See `docs/CLAIMS.md`.
### Added
- `docs/CLAIMS.md` (claims register with evidence classes); E8 checks in `validation/recompute_headlines.py`; test for the multi-way bootstrap.
### Git
- Commits before v0.5.0 carry the author e-mail `muhammadyasir110@users.noreply.github.com`. From v0.5.0 the owner's established author identity is used. Existing history, including the unpushed commit `e0661b7`, was not rewritten (an amend of `e0661b7` was considered and not carried out).

## v0.4.0 — not released separately (included in v0.5.0)
### Added
- M5 secondary-benchmark pipeline (`rdf/m5.py`, `scripts/run_m5.py`, `tests/test_m5.py`), with the protocol fixed before data access. **Not run on real data.**
- `validation/`: `recompute_headlines.py` (95 author-side checks via a separate code path), `REPRODUCE.md` (external reviewer procedure), `MANIFEST_reports.json`.
- `docs/COMPLETION_GATES.md`.
- Edge-case and isolation tests (`tests/test_edge_cases.py`), including a static check that only `evaluate_final.py` uses final-test dates as values.

### Fixed
- `scripts/run_m5.py`: RMSSE was grouped without the model key (found in a synthetic smoke run, before any real data).
- Report: the v0.2 E6 segment section is marked superseded; its failure-case readings are re-checked against corrected labels by code.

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
