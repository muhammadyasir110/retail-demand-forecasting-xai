# Claims register — retail-demand-forecasting-xai (v0.5.5, 2026-12-16)

Every headline number, its evidence class and where to verify it. Classes: **Verified** = experimental result on real Favorita data, regenerated and cross-checked by `validation/recompute_headlines.py` (author-side, not independent) · **Preliminary** = executed, but rests on one run or one configuration · **Pending** = not yet run · **Withdrawn / superseded** = no longer supported, kept for the record.

Units: 1,782 Favorita store × product-family daily series (54 stores × 33 families), 1–16 days ahead. Intervals are dependence-aware (stores, families and dates resampled; `reports/e8_dependence_bootstrap.csv`) unless stated.

| # | Claim | Class | Evidence |
|---|---|---|---|
| 1 | Global XGBoost has the lowest mean development WAPE: 0.123 (folds 1–4) vs 0.130 Random Forest, 0.143 seasonal 4-week MA, 0.164 ETS(A,N,A) | Verified | `reports/e2_overall.csv`, `ets_per_fold.csv` |
| 2 | XGBoost vs seasonal 4-week MA, pooled development: ΔWAPE −0.020, 95% interval [−0.036, −0.005] | Verified | `e8_dependence_bootstrap.csv` |
| 3 | Locked final test (2017-07-31…08-15, evaluated once): XGBoost WAPE 0.143, seasonal MA 0.176; ΔWAPE −0.033 [−0.057, −0.010] (interval computed post hoc on the locked predictions) | Verified | `final_test.csv`, `final_test_meta.json`, `e8_dependence_bootstrap.csv` |
| 4 | XGBoost vs Random Forest, pooled development: ΔWAPE −0.0065 [−0.014, −0.0002]; final test −0.016 [−0.030, −0.001] | Verified (small effect) | `e8_dependence_bootstrap.csv` |
| 5 | XGBoost is better than the seasonal MA in each fold separately | Withdrawn as an inferential claim: the point estimate favours XGBoost in all 4 folds, but folds 1, 2 and 4 include zero under the dependence-aware interval (fold 4 is a near tie) | `e8_dependence_bootstrap.csv` |
| 6 | Random Forest beats the seasonal MA; ETS(A,N,A) is worse than the seasonal MA | Withdrawn as inferential claims (intervals include zero under store × family × date resampling); point estimates unchanged | `e8_dependence_bootstrap.csv` |
| 7 | XGBoost is better on erratic series | Withdrawn (interval includes zero). Smooth and lumpy classes: XGBoost better (lumpy interval very wide); intermittent: no difference | `e8_dependence_bootstrap.csv`, `e7_by_demand_class.csv` |
| 8 | XGBoost is much worse than the seasonal MA on the 65 series in the "insufficient" demand class (too few non-zero days to classify): ΔWAPE +1.44 | Verified descriptively; no interval is defined (many resamples have zero actuals). By calendar history length (<1 year) XGBoost and the seasonal MA are equal (0.116 vs 0.117) | `e7_by_demand_class.csv`, `e7_by_history_bucket.csv`, `e7_bootstrap_ci.csv` |
| 9 | Seed stability: XGBoost WAPE varies by ≤ 0.004 across seeds 0–2 per fold | Verified | `e7_seeds.csv` |
| 10 | 80% quantile intervals cover 86.4% on development folds 2–4 (over-coverage) and 84.6% on the final test | Verified | `e4_summary.json`, `final_test_meta.json` |
| 11 | Conformal recalibration: no variant improves the interval score; the Mondrian log-scale variant narrows intervals with 79.9% coverage, but fold 4 under-covers; no coverage guarantee under temporal dependence | Verified (negative finding) | `conformal_summary.csv`, `conformal_per_fold.csv` |
| 12 | SHAP feature-importance rankings are stable across folds (Spearman 0.979–0.991); attributions are predictive associations, not causal effects | Verified (associational) | `e5_shap_importance.csv`, `e5_summary.json` |
| 13 | Temporal CNN (decision rule fixed in advance) is not justified: WAPE 0.163 vs 0.123, worse in 4/4 folds | Verified (negative finding; one seed, one architecture) | `tcn_decision.json` |
| 14 | M5 replication (store_dept and item_store levels, RMSSE) | **Pending**: pipeline implemented and tested on synthetic data; requires the owner to accept the Kaggle M5 rules | `rdf/m5.py`, `scripts/run_m5.py`, `docs/RESEARCH_DESIGN.md` |
| 15 | v0.2 failure-case reading "WAPE > 0.34 for lumpy and erratic series" | Withdrawn (wrong demand-class labels; erratic XGBoost WAPE is 0.275 after correction) | RESULTS E6/E7 |
| 16 | Independent external reproduction | **Pending** | `validation/REPRODUCE.md` |
| 17 | Stress periods fixed before seeing results (one 16-day window each): during the April 2016 earthquake XGBoost was **worse** than the seasonal MA (WAPE 0.290 vs 0.253); over Christmas 2016 it was better than all baselines (0.228 vs ≥ 0.325) | Preliminary (single window each, no interval) | `e7_stress_folds.csv`, RESULTS "Stress folds" |

Not claimed: causal promotion effects, business value of forecasts, deployment, publication, or results on other retailers.
