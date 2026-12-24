# Empty Rooms, Full Plan

**A cancellation, demand and pricing guard for seasonal resorts.**
DS 4115 Marketing Analytics · Fall 2026 · United International University

Hotels lose income when booked guests cancel too late to resell the room, and when deep discounts fail to bring extra guests. This project uses 119,390 real hotel bookings to predict cancellations, forecast real demand, test common policies (deposits, reconfirmation, discounts) and produce a weekly plan of how many rooms to sell through each channel. The motivating case is Bangladesh's seasonal beach resorts, such as those in Cox's Bazar.

## Workflow

| Stage | Command | What it produces | Status |
| --- | --- | --- | --- |
| Data preparation, KPIs, EDA | `python -m erfp prepare` | Clean table, nightly occupancy, capacity, KPI tables, Sheets exports, EDA figures | done |
| Segmentation and package rules | `python -m erfp segment` | Guest segments (RFM, K-Means), bundles (Apriori, FP-Growth) | done |
| Cancellation model | — | Calibrated risk scores with SHAP reasons | planned |
| Demand forecast | — | Weekly net-demand forecast | planned |
| Policy tests | — | A/B design; causal deposit study | planned |
| Price elasticity | — | Elasticity by season and segment | planned |
| Channel plan | — | Overbooking and pricing plan (PuLP) | planned |
| Dashboard and app | — | Tableau Public story, Streamlit risk checker | planned |

## Repository layout

```
.
├── CLAUDE.md              # instructions for Claude Code (rules + current task)
├── README.md
├── config.yaml            # every path, date, threshold and assumption
├── pyproject.toml
├── requirements.txt
├── src/erfp/              # the reusable package
│   ├── config.py          # config, paths, I/O helpers, logging, timing
│   ├── data.py            # download, validate, audit raw data
│   ├── clean.py           # cleaning rules with an audit log
│   ├── features.py        # engineered features, feature sets, preprocessor, time split
│   ├── occupancy.py       # nightly occupancy and capacity estimate
│   ├── kpis.py            # KPI tables, Sheets exports, cancellation-rate and outlier tables
│   ├── viz.py             # plot style and figures
│   ├── pipeline.py        # stages and the summary report
│   └── __main__.py        # `python -m erfp <stage>`
├── notebooks/             # narrative notebooks (numbered by topic)
├── tests/                 # pytest checks
├── data/raw/              # raw CSV (git-ignored) + MANIFEST.json
├── data/processed/        # parquet files (git-ignored, re-created by the pipeline)
├── outputs/
│   ├── tables/            # CSV tables
│   ├── figures/           # PNG figures (eda_*, later seg_*, model_*, …)
│   ├── sheets/            # CSVs for Google Sheets
│   └── summary.md         # auto-generated report, one section per stage
└── sheets/                # Google Sheets workbook exported as .xlsx
```

## Setup

```bash
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Run

```bash
python -m erfp prepare             # download → clean → occupancy → KPIs → figures → summary
pytest
```

## Data

Hotel Booking Demand dataset: Antonio, N., de Almeida, A., & Nunes, L. (2019). *Hotel booking demand datasets.* Data in Brief, 22, 41–49. https://doi.org/10.1016/j.dib.2018.11.126 — downloaded from the TidyTuesday mirror (2020-02-11). The raw file is not committed; the pipeline downloads it and checks its SHA-256 against `config.yaml`. See the original article for licence terms.

## Team

| Name | ID | Responsibilities |
| --- | --- | --- |
| _Nurul Labib Sayeedi_ | _0152410045_ | |
| _Rubaya Tabassum_ | _0152410016_ | |
| _Ariful Ekraj Hridoy_ | _0152410013_ | |
| _Mehraj Mahmood_ | _0152410011_ | |
