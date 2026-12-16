# External reproduction procedure (for an independent reviewer)

**Status: independent validation has not been performed.** Every check so far was run by the author's side. This file is the package that lets a separate person, on a separate machine, verify the results. Agreement between their run and the committed reports is what counts as independent validation.

## 0. What you need
- Python 3.13 (the version used); 2+ CPU cores, about 8 GB RAM, about 3 GB of disk. The full pipeline takes several hours on 2 cores.
- A Kaggle account that has joined *Store Sales – Time Series Forecasting* (academic, non-commercial use). The data is not in this repository and must not be redistributed.

## 1. Fresh environment and tests (about 10 minutes)
```bash
git clone <repository URL> && cd retail-demand-forecasting-xai
python3.13 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```
Expected: all tests pass. Tests that need Kaggle-derived files skip with a reason.

## 2. Data provenance
Download the competition files into `data/raw/favorita/`, then:
```bash
python scripts/audit_data.py --out /tmp/my_audit.json
diff <(python -c "import json;d=json.load(open('/tmp/my_audit.json'));print({k:v.get('sha256') for k,v in d['files'].items()})") \
     <(python -c "import json;d=json.load(open('reports/data_audit.json'));print({k:v.get('sha256') for k,v in d['files'].items()})")
```
Expected: no difference. Any difference means a different data version, and all downstream numbers may differ.

## 3. Re-run the pipeline into a scratch copy
Run the commands in README §Reproduce in order. **Do not run `scripts/evaluate_final.py`** unless you are deliberately re-running the single final test in your copy. The script refuses to run if `reports/final_test_meta.json` exists; delete that file only in your scratch copy.

## 4. Compare
```bash
python validation/recompute_headlines.py
```
This recomputes the headline metrics from the forecast files your run produced, using a code path separate from the report scripts. It also checks:
- final-test isolation (development table, tuning folds, forecast dates, code-level date use, one commit for the final-test result);
- the raw-data checksums;
- that the paired-bootstrap interval reproduces with another resampling seed;
- that the E8 dependence-aware point estimates equal the WAPE differences recomputed directly from the forecast files and from `final_test.csv`.

Then compare your `reports/*.csv` with the committed ones. `validation/MANIFEST_reports.json` lists their SHA-256 hashes.

Expected agreement: deterministic outputs (baselines, ETS, data audit) match exactly. XGBoost, Random Forest and the TCN are seeded but can differ slightly across library versions or CPUs, so compare their metrics to about 1e-3 WAPE.

## 4b. Headline values to reproduce (from `docs/CLAIMS.md`)
| Quantity | Expected | Tolerance |
|---|---|---|
| Mean development WAPE, XGBoost (folds 1–4) | 0.1232 | 1e-3 |
| Mean development WAPE, seasonal 4-week MA | 0.1432 | exact (deterministic) |
| Final-test WAPE, XGBoost / seasonal MA | 0.1433 / 0.1760 | 1e-3 / exact |
| E8 ΔWAPE XGBoost − seasonal MA, pooled dev, store × family × date 95% interval | −0.0200 [−0.036, −0.005] | point 1e-3; limits ±0.005 (Monte Carlo) |
| E8 final-test ΔWAPE, same interval | −0.0326 [−0.057, −0.010] | as above |
| 80% quantile coverage, folds 2–4 | 0.864 | 2e-3 |

The claims you should be able to confirm or refute are listed with their evidence files in `docs/CLAIMS.md`. Please mark each as reproduced, not reproduced, or not checked.

## 5. What to report back
- Your environment (OS, CPU, `pip freeze`).
- The output of steps 1, 2 and 4.
- Every metric that differs by more than the stated tolerance.
- Any claim in `reports/RESULTS.md` you could not trace to a file.
