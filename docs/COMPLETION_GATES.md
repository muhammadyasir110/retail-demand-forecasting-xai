# Completion gates — retail-demand-forecasting-xai (v0.5.4, 2026-12-16)

Status values: **Met** (evidence linked) · **Partially met** · **Pending** · **Blocked** (reason given). Author-side checks are never counted as independent validation.

| Gate | Status | Evidence / reason |
|---|---|---|
| A. Implementation complete | Met for Favorita; M5 code implemented, tested on synthetic data only | `rdf/`, `scripts/`; `rdf/m5.py`, `scripts/run_m5.py`, `tests/test_m5.py` |
| B. Experiments complete | Met for Favorita; **M5 pending** | E1–E8, ETS, conformal, TCN with saved outputs in `reports/`. M5 needs the owner to accept the Kaggle M5 rules (not done on the owner's behalf) |
| C. Methodology and statistical reporting | Met for Favorita | Protocol change log (`docs/RESEARCH_DESIGN.md`); dependence-aware intervals (E8) replace the series bootstrap for inference; withdrawn claims listed in `docs/CLAIMS.md`; conformal non-guarantee stated; SHAP described as associational |
| D. Reproducibility (author side) | Met | Fresh venv on a clean copy: tests pass (see `validation/VALIDATION_REPORT.md` and the v0.5 release notes); `validation/recompute_headlines.py` 101/101 checks (separate code path, final-test isolation, checksums, bootstrap re-estimate, E8 cross-checks); report hashes in `validation/MANIFEST_reports.json` |
| E. Independent validation | **Pending** | No other person or institution has re-run the pipeline. Package: `validation/REPRODUCE.md` (with expected values and tolerances), `docs/CLAIMS.md` |
| F. Documentation complete | Met (M5 marked pending) | README, RESULTS (generated), CLAIMS, RESEARCH_DESIGN, DATASET, DEPLOYMENT, CHANGELOG, this file |
| G. Research package ready | Partially met | Results, methods, limitations and claims register are written. Missing: independent validation, M5 replication, a wider literature review. Not submitted anywhere |
| H. Public GitHub release | Met, except tags | https://github.com/muhammadyasir110/retail-demand-forecasting-xai — created 2026-12-16 as private, made **public** on 2026-12-16 after a full-history security and licensing audit; verified from an unauthenticated session (repository page, README, CLAIMS, REPRODUCE, RESULTS, LICENSE and commit history return HTTP 200 while a private control repository returns 404; anonymous clone matches `main`). Release tags (v0.2-baseline … v0.5.3) are local only: the tag push was refused by the publishing session's network policy. Owner-side command: `git push origin --tags` |
| I. Portfolio / demo readiness | Completed within scope | Project page on https://yasirkhanmazari.vercel.app with public GitHub links; local Streamlit demo; no public live demo, because it would need the Kaggle data |
