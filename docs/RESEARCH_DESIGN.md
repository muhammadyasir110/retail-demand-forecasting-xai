# Research Design — Explainable Machine Learning for Multi-Horizon Retail Demand Forecasting

Status: **design frozen before any model was fitted on real data** (v0.1, 2026-12-14).
Changes after data inspection are logged in Section 9 with a reason.

## 1. Research questions

Let $y_{i,t}$ be unit sales of series $i$ (store × product family) on day $t$, $o$ a forecast origin and $h \in \{1,\dots,16\}$ the horizon.

- **RQ1 (accuracy vs. horizon).** How does the out-of-sample error of statistical baselines, linear, tree-ensemble and neural models change with $h$, measured by WAPE, RMSE and RMSLE under rolling-origin evaluation?
- **RQ2 (feature contribution).** What is the marginal predictive contribution of calendar, holiday, promotion, store and product feature groups, estimated by grouped ablation $\Delta\text{WAPE}_g = \text{WAPE}(\mathcal{F}\setminus g) - \text{WAPE}(\mathcal{F})$?
- **RQ3 (uncertainty).** Do quantile models produce calibrated intervals — is empirical coverage of the nominal 80% interval $[\hat q_{0.1}, \hat q_{0.9}]$ close to 0.80 across horizons — and how does pinball loss compare with residual-quantile baselines?
- **RQ4 (explanation).** Which features dominate SHAP attributions of the best model, and are attributions stable across backtest folds (rank correlation of mean $|\phi|$ between folds)?
- **RQ5 (heterogeneity).** How does relative performance differ across demand classes (smooth / erratic / intermittent / lumpy; Syntetos et al., 2005), product families and store types?

SHAP values describe how the fitted model uses its inputs. They are **predictive associations, not causal effects**; e.g. a large promotion attribution does not estimate the causal uplift of promotions, because promotions are not randomly assigned.

## 2. Data

| Role | Dataset | Status |
|---|---|---|
| Primary | Corporación Favorita, Kaggle "Store Sales – Time Series Forecasting" | Awaiting files (Kaggle host blocked in build environment; user uploading) |
| Secondary benchmark | M5 Forecasting – Accuracy (Walmart) | Later phase, same pipeline at a reduced hierarchy level |
| Fallback | UCI Online Retail II, CC BY 4.0 | Used only if the primary is unavailable |

Kaggle's `test.csv` has no labels, so it **cannot** serve as a test set. The untouched final test window is the **last 16 days of `train.csv`** (matching the competition horizon). Details, checksums and licences: `docs/DATASET.md`.

## 3. Problem formulation

Direct multi-horizon strategy with one global model:
$$\hat y_{i,o+h} = F\big(x_i^{\text{static}},\; x_{i,\le o}^{\text{past}},\; x_{i,o+h}^{\text{known}},\; h\big).$$
Past features (lags, rolling means/std, zero share, same-weekday lags) use only $y_{i,t}, t\le o$. Known-in-advance features at the target date: calendar, holidays, and **planned promotions** (`onpromotion`). Treating promotions as known in advance is an assumption (it matches the Kaggle setup, where `test.csv` supplies them); RQ2 reports results with and without it. Oil price and store transactions are used **only at the origin**, never at the target date.

Target transform: models are fit on $\log(1+y)$ and back-transformed; this aligns training with RMSLE. Back-transformation bias for MAE/WAPE is reported, not hidden.

## 4. Validation protocol (leakage-free)

1. **Final test**: last 16 days, scored exactly once by `scripts/evaluate_final.py` after all choices are frozen.
2. **Development**: everything before the test window minus a 0-day gap (features already use only $t\le o$).
3. **Rolling-origin backtest** inside development: $k=4$ expanding-window folds with non-overlapping 16-day validation windows (Tashman, 2000; Bergmeir & Benítez, 2012).
4. Hyperparameters are tuned on folds 1–3; fold 4 checks the selection. Random K-fold is not used anywhere.
5. Automated guards: `assert_no_leakage`, and a unit test that perturbs all data after the origin and asserts features are unchanged.

## 5. Models (baselines first)

| Family | Model | Note |
|---|---|---|
| Naive | Seasonal naive (m=7), moving average (28 d), seasonal MA (4 weeks) | Implemented and tested |
| Statistical | ETS per series (statsmodels) on a series sample if run time allows | Decided after timing |
| Linear | Ridge on the full feature set (one-hot categoricals, standardised) | |
| Trees | Random Forest, XGBoost (global) | |
| Quantile | XGBoost with pinball objective at τ ∈ {0.1, 0.5, 0.9}; residual-quantile baseline | |
| Neural | Temporal CNN, **only if** it beats XGBoost on the validation folds by a margin worth its cost; CPU-only environment, so trained at a level chosen after timing | Justification required |

## 6. Metrics

MAE, RMSE, WAPE $=\sum|y-\hat y|/\sum|y|$, RMSLE, MASE (Hyndman & Koehler, 2006), pinball loss and interval coverage/width (Gneiting & Raftery, 2007). Reported per horizon, per fold, per demand class, per family and per store type, with mean ± std over folds. Paired comparisons use per-series errors (Diebold–Mariano style tests to be added only with correct HAC variance, otherwise omitted).

## 7. Experiments

| ID | Experiment | Output |
|---|---|---|
| E1 | Baselines × 4 folds × 16 horizons | Table 1 |
| E2 | Ridge / RF / XGBoost, tuned | Table 2, horizon curves |
| E3 | Grouped feature ablation (7 groups) | Table 3 |
| E4 | Quantile models: pinball, coverage per horizon | Table 4, reliability plot |
| E5 | SHAP (TreeExplainer) global + local; fold stability | Figures |
| E6 | Segment analysis by demand class / family / store type | Table 5 |
| E7 | Robustness: seeds (5), training-window length, earthquake period (Apr 2016) in/out, promotion-known vs unknown | Table 6 |
| E8 | M5 replication at a reduced level | Appendix |

Seeds, configs and package versions are logged to MLflow (`mlruns/`, local) and to `reports/runs/*.json`.

## 8. Threats to validity (known in advance)

- Sales are censored by stockouts; the target is sales, not true demand.
- Favorita has known disruptions (e.g. the April 2016 Ecuador earthquake); treated in E7, not silently dropped.
- Store-family aggregation hides item-level intermittency.
- One retailer, one country: external validity is tested only via M5.

## 9. Change log

- 2026-12-14: v0.1 design written before data access.
- 2026-12-14 (after audit, before any model fit): files match the expected schema; 3,000,888 rows, 1,782 series, 2013-01-01 to 2017-08-15; four 25-December dates are absent (re-inserted as closed days, `closed_day` added as a known-in-advance feature). 53 series never record a sale; 792 series start after March 2013 (families that begin being recorded later across stores), so training origins start 2015-08-01, after these structural zeros. 96 series are all-zero in the last 56 days. Demand classes (last 365 dev days): smooth 1106, erratic 278, intermittent 226, lumpy 106, insufficient 66. The month after the 16-Apr-2016 earthquake has about 18% higher national sales than the month before; this is handled in E7, not removed.
- 2026-12-14: the MLflow file backend is deprecated in the installed version; tracking uses a local SQLite store (`mlflow.db`, not committed).
- 2026-12-14: the statsmodels ETS-per-series baseline is deferred; E1 uses three naive baselines, and seasonal MA (4 weeks) is the reference baseline.
- 2026-12-15 (v0.3, before running the new experiments): audit found that E6 demand classes were computed from weekly-sampled values; classes are recomputed from daily history (`scripts/e7_analysis.py`) and the original table is kept. ETS(A,N,A) and ETS(A,Ad,A) on log1p, 364-day window, added on the same folds. **Temporal CNN decision rule, fixed before any TCN run:** justified only if its 4-fold mean WAPE is ≥ 0.005 below XGBoost's and it is worse than XGBoost on at most one fold; budget = one architecture, 8 epochs, seed 0. E7 stress folds fixed in advance: origins 2016-04-15 (earthquake) and 2016-12-15 (Christmas/New Year), outside the main backtest. TCN implementation flaw found after the first TCN run (v1): its training origins used a 7-day stride from a Saturday, so every training window ended on a Saturday, while fold origins end on Sat/Mon/Wed/Fri. v1 fold WAPEs (0.152/0.506/0.547/0.258) track the origin weekday, not model capacity. v2 uses a 3-day stride (all weekdays); architecture, epochs, seed and the decision rule are unchanged; v1 outputs are kept. Conformal calibration is designed and evaluated on development folds only; the final-test window is not used, because its quantile forecasts were not stored and re-running the locked script is not allowed.

## References (each verified to exist on 2026-12-14)

- Bergmeir, C., & Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation. *Information Sciences*, 191, 192–213. doi:10.1016/j.ins.2011.12.028
- Chen, D., Sain, S. L., & Guo, K. (2012). *Journal of Database Marketing & Customer Strategy Management*, 19(3). UCI Online Retail introductory paper (full title to be confirmed before citing in the report).
- Cook, A., DanB, inversion, & Holbrook, R. (2021). *Store Sales – Time Series Forecasting*. Kaggle.
- Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *JASA*, 102(477), 359–378. doi:10.1198/016214506000001437
- Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting*, 22(4), 679–688.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS 30*, 4765–4774.
- Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2022). M5 accuracy competition: Results, findings, and conclusions. *International Journal of Forecasting*, 38(4), 1346–1364.
- Syntetos, A. A., Boylan, J. E., & Croston, J. D. (2005). On the categorization of demand patterns. *JORS*, 56(5), 495–503. doi:10.1057/palgrave.jors.2601841
- Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: an analysis and review. *International Journal of Forecasting*, 16(4), 437–450.
- Theodorou, E., Wang, S., Kang, Y., Spiliotis, E., Makridakis, S., & Assimakopoulos, V. (2022). Exploring the representativeness of the M5 competition data. *International Journal of Forecasting*, 38(4), 1500–1506.

The literature review is a starting set; it will be extended (e.g. gradient-boosting and deep models in retail forecasting) with each entry verified before it is cited.
- 2026-12-15 (v0.4, written before any M5 data was available): **M5 secondary benchmark protocol.** Data = Kaggle "M5 Forecasting - Accuracy" (sales_train_evaluation.csv, calendar.csv, sell_prices.csv). Levels: store × department (70 aggregated series) and all items of store CA_1 (item level). Horizon 28 (the M5 horizon). Development ends d_1913; 4 rolling-origin folds of 28 days; final test d_1914–d_1941, evaluated once (locked). Models: seasonal naive, 28-day MA, seasonal MA (4 weeks), and XGBoost with the Favorita-selected configuration and **no M5-specific tuning** (a transfer test). Known covariates: SNAP flag, event flag, (mean) log sell price, listing indicator. Metrics: WAPE, MAE, RMSE, RMSLE and unweighted mean RMSSE. The official WRMSSE (12 aggregation levels, sales-weighted) is **not** reproduced, so no comparison with the M5 leaderboard is claimed.
