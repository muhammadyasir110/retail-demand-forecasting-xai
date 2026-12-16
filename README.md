# Explainable Multi-Horizon Retail Demand Forecasting

Research code for forecasting daily unit sales of 1,782 store × product-family series (Corporación Favorita, Ecuador) 1–16 days ahead. It covers leakage-checked rolling-origin evaluation, a single untouched final test, quantile uncertainty with a conformal-calibration study, SHAP explanations, robustness analysis and an evidence-based decision on a Temporal CNN.

**Status (v0.6.0, 2026-12-16):** complete within its stated Favorita scope; the M5 benchmark is **pending**; independent validation is **pending**. Every headline claim with its evidence class (verified, simulated, preliminary, pending, withdrawn) is in [docs/CLAIMS.md](docs/CLAIMS.md); completion gates are in [docs/COMPLETION_GATES.md](docs/COMPLETION_GATES.md). The external reproduction package is [validation/REPRODUCE.md](validation/REPRODUCE.md). The M5 benchmark is implemented but **not run** (data access pending). Changes: [CHANGELOG.md](CHANGELOG.md). All results and their caveats are in [reports/RESULTS.md](reports/RESULTS.md), generated from experiment outputs by `scripts/make_report_v03.py`. The numbers in *Results at a glance* below are copied from `docs/CLAIMS.md`, which links each one to its evidence file; `validation/recompute_headlines.py` re-derives them. The companion project [inventory-risk-optimization](https://github.com/muhammadyasir110/inventory-risk-optimization) uses these forecasts for simulated replenishment decisions.

## Results at a glance (real Favorita sales; verified unless marked)

| Finding | Value |
|---|---|
| Mean development WAPE (4 rolling origins) | XGBoost 0.123 · Random Forest 0.130 · seasonal 4-week MA 0.143 · ETS(A,N,A) 0.164 |
| XGBoost − seasonal MA, pooled development | −0.020, 95% CI −0.036 to −0.005 (stores, families and dates resampled) |
| Final test, evaluated once | XGBoost 0.143 vs seasonal MA 0.176; difference −0.033, 95% CI −0.057 to −0.010 |
| 80% quantile intervals | 86.4% coverage on development folds (over-coverage), 84.6% on the final test |
| Conformal recalibration | No variant improves the interval score (negative result); no guarantee under temporal dependence |
| Stress periods (preliminary, one window each) | Earthquake, April 2016: XGBoost **worse** than the seasonal MA (0.290 vs 0.253). Christmas 2016: better than all baselines (0.228) |
| Sparse series (65 series with too few non-zero days to classify) | XGBoost much **worse** than the seasonal MA (ΔWAPE +1.44; descriptive, no interval) |
| Temporal CNN | Worse in 4/4 folds (0.163); rejected by a rule fixed in advance |
| Withdrawn in v0.5 | Single-fold superiority; XGBoost better on erratic series; Random Forest better than, and ETS worse than, the seasonal MA |
| M5 benchmark | **Pending** (pipeline tested on synthetic data only; no M5 result exists) |

**Contribution.** This is a carefully evaluated forecasting study, not a new algorithm. It provides a leakage-checked comparison of statistical, tree-based and neural forecasters on 1,782 series, with honest uncertainty: dependence-aware intervals, a calibration study with a negative result, and explanation stability. Its forecasts drive the companion decision study [inventory-risk-optimization](https://github.com/muhammadyasir110/inventory-risk-optimization). The work is not peer-reviewed and has not been independently reproduced.

**For reviewers.** Start with `docs/CLAIMS.md` (claims and evidence), `reports/RESULTS.md` (all tables), and `validation/REPRODUCE.md` (step-by-step reproduction with expected values). The Kaggle data must be downloaded separately (`docs/DATASET.md`).

## Research questions
RQ1 accuracy vs horizon; RQ2 feature-group contribution; RQ3 calibrated uncertainty; RQ4 stability of explanations; RQ5 heterogeneity across demand patterns. Details: [docs/RESEARCH_DESIGN.md](docs/RESEARCH_DESIGN.md), which includes a dated change log of every protocol decision.

## Data
Kaggle *Store Sales – Time Series Forecasting* (Favorita). Academic, non-commercial use under the competition rules; **raw data is never committed or redistributed**. Download, checksums, data dictionary and licence: [docs/DATASET.md](docs/DATASET.md). The checksum audit of the files used is `reports/data_audit.json`.

## Methods (summary)
| Component | Implementation |
|---|---|
| Validation | 4 expanding-window folds, 16-day windows ending 2017-07-30; final test 2017-07-31 – 08-15, evaluated once (`scripts/evaluate_final.py` refuses to run twice) |
| Baselines | seasonal naive, moving average, seasonal MA (4 weeks), ETS(A,N,A) and ETS(A,Ad,A) per series |
| Models | Ridge, Random Forest, XGBoost (global, direct multi-horizon, log1p target), Temporal CNN (dilated causal convolutions) |
| Uncertainty | XGBoost quantile regression; split-conformal (CQR) variants calibrated on earlier folds |
| Explanations | TreeSHAP (global, local, fold stability); grouped feature ablation |
| Robustness | seeds, pre-specified stress periods (2016 earthquake, Christmas), segments, dependence-aware (store × family × date) bootstrap CIs; series-bootstrap CIs kept for comparison |
| Tracking | MLflow (local SQLite `mlflow.db`, not committed), JSON run records in `reports/runs/` |

## Reproduce
Python 3.13 was used; pinned versions are in `requirements.txt` (PyTorch is only needed for the Temporal CNN).
```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m pytest                                   # unit + pipeline tests (no Kaggle data needed)
# place Kaggle files in data/raw/favorita/ (docs/DATASET.md), then:
python scripts/audit_data.py                       # verify checksums
python scripts/run_baselines.py                    # E1
python scripts/tune.py && python scripts/train_backtest.py      # tuning (folds 1-3), E2/E6
python scripts/quantile_shap_ablation.py all       # E3 ablation, E4 quantiles, E5 SHAP
python scripts/run_ets.py                          # ETS baseline
python scripts/e7_refits.py && python scripts/e7_analysis.py   # E7 robustness
python scripts/e8_dependence_bootstrap.py           # E8 dependence-aware intervals (v0.5)
python scripts/conformal.py                        # conformal calibration study
python scripts/run_tcn.py                          # Temporal CNN (decision rule fixed in advance)
python scripts/export_forecasts_for_inventory.py   # input for the inventory project
python scripts/make_report_v03.py                  # regenerate reports/RESULTS.md
python validation/recompute_headlines.py           # author-side reproduction checks
python scripts/run_m5.py --level store_dept        # M5 benchmark, after placing M5 files in data/raw/m5/
streamlit run app/streamlit_app.py
```
`scripts/evaluate_final.py` was run once (2026-12-15). Re-running it is blocked by a lock file by design. On 2 CPU cores the full pipeline takes several hours. Seeds are fixed (0 unless stated).

## Application
`app/streamlit_app.py` covers model comparison, horizon curves, robustness, interval calibration, SHAP and the TCN decision. Without the Kaggle-derived files it runs in **public mode** (aggregated reports only); series-level views need the local pipeline.


**Local demo.** `RDF_PUBLIC_MODE=1 streamlit run app/streamlit_app.py` shows aggregated results only (public mode); without the env variable and with locally built Kaggle-derived files, the app adds live per-series views. It is not deployed publicly because those views depend on Kaggle data that may not be redistributed.

![App in public mode](docs/figures/app_public_mode.png)

## Limitations
Sales are censored demand. There is one retailer and one country. The model fails to anticipate sudden shocks such as the 2016 earthquake, and the M5 replication is pending (it needs acceptance of the Kaggle M5 rules; no M5 result exists). Conformal intervals reach marginal but not conditional coverage, and no coverage guarantee holds under temporal dependence. SHAP is associational. Compute limited some experiments, which is noted where it applies.

## Citation and rights

**Publicly viewable — all rights reserved — no general reuse permission granted.** The code and documentation are published for inspection only; no licence to use, modify, redistribute or incorporate them is granted, and such use requires prior written permission from the author (see [NOTICE.md](NOTICE.md)). Versions from 15 December 2026 up to the rights correction of 16 December 2026 carried an MIT licence file; those commits remain in the history, and [NOTICE.md](NOTICE.md) explains that this change does not claim to withdraw permissions already granted for copies of those versions. Data: Kaggle competition rules; the data and anything derived from it are not included. Cite via [CITATION.cff](CITATION.cff).
