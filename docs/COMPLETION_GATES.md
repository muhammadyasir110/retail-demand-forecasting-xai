# Completion gates — retail-demand-forecasting-xai (v0.6.0, 2026-12-16)

Status values: **Met** (evidence linked) · **Partially met** · **Pending** · **Blocked** (reason given). Author-side checks are never counted as independent validation.

| Gate | Status | Evidence / reason |
|---|---|---|
| A. Implementation complete | Met for Favorita; M5 code implemented, tested on synthetic data only | `rdf/`, `scripts/`; `rdf/m5.py`, `scripts/run_m5.py`, `tests/test_m5.py` |
| B. Experiments complete | Met for Favorita; **M5 pending** | E1–E8, ETS, conformal, TCN with saved outputs in `reports/`. M5 needs the owner to accept the Kaggle M5 rules (not done on the owner's behalf). Checked again on 2026-12-16: the M5 data page shows the files only after joining the competition, and the owner's Kaggle account has not joined; no lawful alternative copy was used |
| C. Methodology and statistical reporting | Met for Favorita | Protocol change log (`docs/RESEARCH_DESIGN.md`); dependence-aware intervals (E8) replace the series bootstrap for inference; withdrawn claims listed in `docs/CLAIMS.md`; conformal non-guarantee stated; SHAP described as associational |
| D. Reproducibility (author side) | Met | Fresh venv on a clean copy: tests pass (see `validation/VALIDATION_REPORT.md` and the v0.5 release notes); `validation/recompute_headlines.py` 101/101 checks (separate code path, final-test isolation, checksums, bootstrap re-estimate, E8 cross-checks); report hashes in `validation/MANIFEST_reports.json` |
| E. Independent validation | **Pending** | No other person or institution has re-run the pipeline. Package: `validation/REPRODUCE.md` (with expected values and tolerances), `docs/CLAIMS.md` |
| F. Documentation complete | Met (M5 marked pending) | README, RESULTS (generated), CLAIMS, RESEARCH_DESIGN, DATASET, DEPLOYMENT, CHANGELOG, this file |
| G. Research package ready | Partially met | Results, methods, limitations and claims register are written. Missing: independent validation, M5 replication, a wider literature review. Not submitted anywhere |
| H. Public GitHub release | Met | https://github.com/muhammadyasir110/retail-demand-forecasting-xai is **public** (verified from an unauthenticated session). Rights: publicly viewable, all rights reserved, no general reuse permission (`NOTICE.md`); earlier MIT-licensed commits remain in history. Release v0.5.5 published as a GitHub release (owner-authorised, 2026-12-16; tag created by the GitHub web interface, so it is a lightweight tag); later versions are released the same way. Older local tags (v0.2-baseline … v0.5.4) are not published |
| I. Portfolio / demo readiness | Completed within scope | Project page on https://yasirkhanmazari.vercel.app with public GitHub links; local Streamlit demo; no public live demo, because it would need the Kaggle data |
