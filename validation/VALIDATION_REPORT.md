# Validation report (author-side reproduction, not independent validation)

Checks: 101; passed: 101; failed: 0. Tolerance for recomputed metrics: 0.0005.

| Check | Result | Detail |
|---|---|---|
| checksum train.csv | PASS | 99a1b7f42418 |
| checksum test.csv | PASS | 087ec1ecec76 |
| checksum stores.csv | PASS | af503b2bce11 |
| checksum oil.csv | PASS | 944b23b85758 |
| checksum holidays_events.csv | PASS | 81a183d6c4d6 |
| checksum transactions.csv | PASS | e116384a6981 |
| E2 WAPE moving_average_28 fold 1 | PASS | 0.23519 vs 0.23519 |
| E2 RMSLE moving_average_28 fold 1 | PASS | 0.52360 vs 0.52360 |
| E2 WAPE moving_average_28 fold 2 | PASS | 0.24983 vs 0.24983 |
| E2 RMSLE moving_average_28 fold 2 | PASS | 0.48034 vs 0.48034 |
| E2 WAPE moving_average_28 fold 3 | PASS | 0.24645 vs 0.24645 |
| E2 RMSLE moving_average_28 fold 3 | PASS | 0.45880 vs 0.45880 |
| E2 WAPE moving_average_28 fold 4 | PASS | 0.22348 vs 0.22348 |
| E2 RMSLE moving_average_28 fold 4 | PASS | 0.46876 vs 0.46876 |
| E2 WAPE random_forest fold 1 | PASS | 0.14241 vs 0.14241 |
| E2 RMSLE random_forest fold 1 | PASS | 0.40166 vs 0.40166 |
| E2 WAPE random_forest fold 2 | PASS | 0.12838 vs 0.12838 |
| E2 RMSLE random_forest fold 2 | PASS | 0.39717 vs 0.39717 |
| E2 WAPE random_forest fold 3 | PASS | 0.12463 vs 0.12463 |
| E2 RMSLE random_forest fold 3 | PASS | 0.38405 vs 0.38405 |
| E2 WAPE random_forest fold 4 | PASS | 0.12285 vs 0.12285 |
| E2 RMSLE random_forest fold 4 | PASS | 0.39897 vs 0.39897 |
| E2 WAPE ridge fold 1 | PASS | 0.18521 vs 0.18521 |
| E2 RMSLE ridge fold 1 | PASS | 0.42051 vs 0.42051 |
| E2 WAPE ridge fold 2 | PASS | 0.15557 vs 0.15557 |
| E2 RMSLE ridge fold 2 | PASS | 0.42326 vs 0.42326 |
| E2 WAPE ridge fold 3 | PASS | 0.17235 vs 0.17235 |
| E2 RMSLE ridge fold 3 | PASS | 0.41654 vs 0.41654 |
| E2 WAPE ridge fold 4 | PASS | 0.17214 vs 0.17214 |
| E2 RMSLE ridge fold 4 | PASS | 0.42543 vs 0.42543 |
| E2 WAPE seasonal_ma_4w fold 1 | PASS | 0.15400 vs 0.15400 |
| E2 RMSLE seasonal_ma_4w fold 1 | PASS | 0.49481 vs 0.49481 |
| E2 WAPE seasonal_ma_4w fold 2 | PASS | 0.14913 vs 0.14913 |
| E2 RMSLE seasonal_ma_4w fold 2 | PASS | 0.44472 vs 0.44472 |
| E2 WAPE seasonal_ma_4w fold 3 | PASS | 0.13451 vs 0.13451 |
| E2 RMSLE seasonal_ma_4w fold 3 | PASS | 0.42452 vs 0.42452 |
| E2 WAPE seasonal_ma_4w fold 4 | PASS | 0.13520 vs 0.13520 |
| E2 RMSLE seasonal_ma_4w fold 4 | PASS | 0.44268 vs 0.44268 |
| E2 WAPE seasonal_naive_7 fold 1 | PASS | 0.17827 vs 0.17827 |
| E2 RMSLE seasonal_naive_7 fold 1 | PASS | 0.52958 vs 0.52958 |
| E2 WAPE seasonal_naive_7 fold 2 | PASS | 0.16926 vs 0.16926 |
| E2 RMSLE seasonal_naive_7 fold 2 | PASS | 0.52350 vs 0.52350 |
| E2 WAPE seasonal_naive_7 fold 3 | PASS | 0.16259 vs 0.16259 |
| E2 RMSLE seasonal_naive_7 fold 3 | PASS | 0.51762 vs 0.51762 |
| E2 WAPE seasonal_naive_7 fold 4 | PASS | 0.13968 vs 0.13968 |
| E2 RMSLE seasonal_naive_7 fold 4 | PASS | 0.52117 vs 0.52117 |
| E2 WAPE xgboost fold 1 | PASS | 0.12930 vs 0.12930 |
| E2 RMSLE xgboost fold 1 | PASS | 0.38713 vs 0.38713 |
| E2 WAPE xgboost fold 2 | PASS | 0.12241 vs 0.12241 |
| E2 RMSLE xgboost fold 2 | PASS | 0.38763 vs 0.38763 |
| E2 WAPE xgboost fold 3 | PASS | 0.11301 vs 0.11301 |
| E2 RMSLE xgboost fold 3 | PASS | 0.37362 vs 0.37362 |
| E2 WAPE xgboost fold 4 | PASS | 0.12810 vs 0.12810 |
| E2 RMSLE xgboost fold 4 | PASS | 0.39280 vs 0.39280 |
| E2 forecasts only on development dates | PASS | 2017-07-30 |
| final-test WAPE moving_average_28 | PASS | 0.20812 vs 0.20812 |
| final-test WAPE random_forest | PASS | 0.15964 vs 0.15964 |
| final-test WAPE ridge | PASS | 0.17459 vs 0.17459 |
| final-test WAPE seasonal_ma_4w | PASS | 0.17599 vs 0.17599 |
| final-test WAPE seasonal_naive_7 | PASS | 0.20665 vs 0.20665 |
| final-test WAPE xgboost | PASS | 0.14335 vs 0.14335 |
| final-test window exact | PASS |  |
| final-test lock file present | PASS |  |
| development table has no final-test targets | PASS | 2017-07-30 |
| tuning used folds 1-3 only | PASS | [1, 2, 3] |
| e7_seed_forecasts.parquet only on development dates | PASS | 2017-07-30 |
| ets_forecasts.parquet only on development dates | PASS | 2017-07-30 |
| tcn_forecasts.parquet only on development dates | PASS | 2017-07-30 |
| e4_quantiles.parquet only on development dates | PASS | 2017-07-30 |
| e7_stress_quake.parquet before the final test | PASS | 2016-05-01 |
| e7_stress_holiday.parquet before the final test | PASS | 2016-12-31 |
| no script except evaluate_final.py uses a final-test date as a value | PASS |  |
| final_test.csv written in exactly one commit | PASS | 90d2e6f Final test (single run), reports, README status |
| ETS WAPE ets_AAdA fold 1 | PASS |  |
| ETS WAPE ets_AAdA fold 2 | PASS |  |
| ETS WAPE ets_AAdA fold 3 | PASS |  |
| ETS WAPE ets_AAdA fold 4 | PASS |  |
| ETS WAPE ets_ANA fold 1 | PASS |  |
| ETS WAPE ets_ANA fold 2 | PASS |  |
| ETS WAPE ets_ANA fold 3 | PASS |  |
| ETS WAPE ets_ANA fold 4 | PASS |  |
| seed WAPE fold 1 seed 1 | PASS |  |
| seed WAPE fold 1 seed 2 | PASS |  |
| seed WAPE fold 2 seed 1 | PASS |  |
| seed WAPE fold 2 seed 2 | PASS |  |
| seed WAPE fold 3 seed 1 | PASS |  |
| seed WAPE fold 3 seed 2 | PASS |  |
| seed WAPE fold 4 seed 1 | PASS |  |
| seed WAPE fold 4 seed 2 | PASS |  |
| TCN WAPE fold 1 | PASS |  |
| TCN WAPE fold 2 | PASS |  |
| TCN WAPE fold 3 | PASS |  |
| TCN WAPE fold 4 | PASS |  |
| bootstrap CI reproduced (other seed, ±0.002) | PASS | [-0.0234, -0.0169] vs [-0.0233, -0.0168] |
| uncalibrated 80% coverage (folds 2-4) | PASS | 0.8640 vs 0.8640 |
| E8: 3 schemes per comparison, all intervals contain the point | PASS |  |
| E8 pooled dWAPE xgboost - seasonal_ma_4w recomputed | PASS | -0.02000 vs -0.02000 |
| E8 final-test dWAPE xgboost - seasonal_ma_4w = final_test.csv | PASS | -0.03264 vs -0.03264 |
| E8 pooled dWAPE xgboost - random_forest recomputed | PASS | -0.00649 vs -0.00649 |
| E8 final-test dWAPE xgboost - random_forest = final_test.csv | PASS | -0.01629 vs -0.01629 |
| E8 conclusion: XGB vs seasonal MA (pooled dev, final test) excludes zero under store x family x date | PASS |  |

Report-artifact manifest: `validation/MANIFEST_reports.json` (57 files, SHA-256).
