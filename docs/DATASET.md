# Dataset instructions, provenance and licensing

## Primary: Corporación Favorita — Kaggle "Store Sales – Time Series Forecasting"

- Source: https://www.kaggle.com/competitions/store-sales-time-series-forecasting
- Citation: Alexis Cook, DanB, inversion, Ryan Holbrook (2021). *Store Sales – Time Series Forecasting*. Kaggle.
- Licence (read from the competition Rules page on 2026-12-14): the competition-specific terms state *"DATA ACCESS AND USE: Competition Use and Academic, Non-Commercial Use Only"*. General Rule 7A permits non-commercial use, including academic research and education. Rule 7B forbids redistributing or publishing the data to anyone not participating in the competition. The Rules page states that rules acceptance is not required for this competition, but a signed-in Kaggle account is needed to download.
- Consequences for this repository: it is used for academic, non-commercial research only; **raw files are never committed** (see `.gitignore`); only derived aggregate results, plots and the checksum audit are published; anyone reproducing the work downloads the data themselves from Kaggle.

### How to obtain
1. Sign in to Kaggle, open the competition, accept the rules.
2. Download from the Data tab (or `kaggle competitions download -c store-sales-time-series-forecasting` with your own API token, kept outside the repo).
3. Unzip into `data/raw/favorita/`: `train.csv`, `test.csv`, `stores.csv`, `oil.csv`, `holidays_events.csv`, `transactions.csv`.
4. Run `python scripts/audit_data.py` — it checks columns, row counts, date ranges, nulls and SHA-256 checksums and writes `reports/data_audit.json`. Commit the audit JSON (it contains no raw data) so others can verify they hold identical files.

## Secondary: M5 Forecasting – Accuracy
- Source: https://www.kaggle.com/competitions/m5-forecasting-accuracy/data (Walmart data, competition organised by the University of Nicosia/MOFC). The organisers' repository `Mcompetitions/M5-methods` points to a Google Drive copy; the Kaggle copy is used here.
- Licence (read from the competition Rules page on 2026-12-15): *"DATA ACCESS AND USE: Competition Use, Academic, Non-Commercial Use"*; Rule 7A allows non-commercial use including academic research; Rule 7B forbids redistribution to non-participants. Downloading requires joining the competition (accepting its rules). Third-party re-uploads (e.g. on Zenodo) carrying other licences are **not** used.
- Place `calendar.csv`, `sell_prices.csv`, `sales_train_evaluation.csv` in `data/raw/m5/`; `scripts/run_m5.py` writes `reports/m5_data_audit.json` with SHA-256 checksums.
- Reference: Makridakis, Spiliotis & Assimakopoulos (2022), *IJF* 38(4).

## Fallback: UCI Online Retail II
- Source: https://archive.ics.uci.edu/dataset/502/online+retail+ii — licence **CC BY 4.0** (attribution required); donated 2019; transactions of a UK online retailer, 01/12/2009–09/12/2011.

## Data dictionary (Favorita; to be confirmed by the audit)

| File | Column | Meaning |
|---|---|---|
| train.csv | date | calendar day |
| | store_nbr | store id (54 stores expected) |
| | family | product family (33 expected) |
| | sales | total sales of the family at the store that day; may be fractional (e.g. weight-sold produce) |
| | onpromotion | number of items in the family on promotion that day |
| stores.csv | city, state, type, cluster | store metadata; cluster groups similar stores |
| oil.csv | dcoilwtico | daily oil price (Ecuador is oil-dependent); has gaps |
| holidays_events.csv | type, locale, locale_name, description, transferred | holidays/events; `transferred=True` means moved to another date |
| transactions.csv | transactions | count of transactions per store-day (only for training period) |

Derived columns: `series_id = store_nbr|family`; `closed_day = 1` for calendar dates missing from `train.csv` (re-inserted with `y = 0`, a documented imputation).
