# Empty Rooms, Full Plan

**A cancellation, demand and pricing guard for seasonal resorts.**
DS 4115 Marketing Analytics · Fall 2026 · United International University

Hotels lose income when booked guests cancel too late to resell the room, and when deep discounts fail to bring extra guests. This project uses 119,390 real hotel bookings to:

- predict cancellations
- forecast real demand
- test common policies (deposits, reconfirmation, discounts)
- produce a weekly plan of how many rooms to sell through each channel

The motivating case is Bangladesh's seasonal beach resorts, such as those in Cox's Bazar.

## Workflow

| Stage | Command | What it produces | Status |
| --- | --- | --- | --- |
| Data preparation, KPIs, EDA | `python -m erfp prepare` | Clean table, nightly occupancy, capacity, KPI tables, Sheets exports, EDA figures | done |
| Segmentation and package rules | `python -m erfp segment` | Guest segments (RFM, K-Means), add-on packages (Apriori, FP-Growth) | done |
| Cancellation model | `python -m erfp model` | Calibrated risk scores, reasons, risk bands with actions, leakage audit, money comparison, lite model | done |
| Demand forecast | — | Nightly occupancy and monthly cancellation-rate forecast | next |
| Policy tests | — | A/B test design; causal deposit study | planned |
| Price elasticity | — | Elasticity by season and segment | planned |
| Channel plan | — | Overbooking and channel plan (PuLP) | planned |
| Dashboard and app | — | Tableau Public story; Streamlit "upload your bookings" app | planned |

## Course techniques used so far

| Technique | Where |
| --- | --- |
| Data cleaning, audit log, outlier checks | `prepare` · `clean.py`, `kpis.py` |
| KPI design and dashboarding (Google Sheets) | `prepare` · `sheets/kpis.xlsx` |
| Exploratory data analysis | `prepare` · `eda_*` figures |
| RFM scoring and K-Means segmentation (elbow, silhouette, Davies–Bouldin, stability) | `segment` · `segment.py` |
| Market basket analysis (Apriori, FP-Growth) | `segment` · `rules.py` |
| Classification (logistic regression, random forest, LightGBM) | `model` · `model.py` |
| Class imbalance (class weights, SMOTE) and probability calibration | `model` · `model.py` |
| Model explanation (SHAP) | `model` · `model.py` |
| Decision analysis: money value of predictions, sensitivity, bootstrap | `model` · `decision.py` |

## Headline results so far

All numbers come from `outputs/summary.md`.

**Data and KPIs (2016)**
- **Resort:** cancellation rate 26.6%, occupancy 80.2%, RevPAR €71.6.
- **City:** cancellation rate 40.5%, occupancy 79.8%, RevPAR €83.6.

**Guest segments** (k = 5; stability ARI 0.998)
- The five segments: early-planning long stays, weekday short stays, weekend breaks, last-minute direct & corporate, and family holidays.
- At the resort, early-planning long stays bring 64% of revenue.

**Packages** (one per add-on)
- Half board for long peak-season resort stays (lift 2.6).
- Parking for short B&B resort stays (lift 2.5).
- A "Family Ready" bundle for families.

**Cancellation model** (honest test AUC: logistic regression 0.835, random forest 0.837, LightGBM 0.843; baseline 0.683)
- **Leakage audit:** shuffling bookings instead of splitting by date adds about +0.05 AUC of fake accuracy, with or without duplicate rows. Adding `country` adds +0.04, and `country` is treated as unsafe.
- **Higher AUC did not mean more money.** LightGBM had a significantly higher AUC but earned no more than logistic regression (difference +€16.7k for logistic regression, 95% CI −€0.9k to +€35.2k). Two models with near-equal AUC differed by €34.6k (CI excludes 0).
  - These money values rest on stated, assumed economics: acting early saves 30% of a cancelling booking's value and costs 15% of a staying booking's value. The sensitivity analysis varies both.
- **Resort risk bands:** low, medium and high bookings cancel 17%, 54% and 73% respectively. Each band comes with an action.
- **Lite model** (9 booking-log fields, works in any currency): AUC 0.698. It keeps 82% of the full model's money value.
- **Known limitation:** at the resort, summer cancellations are under-predicted (27.5% predicted vs 35.1% actual), because calibration was fitted on winter months. The forecast stage corrects this.

Data notes:
- `deposit_type = Non Refund` cancels 99%. This is a recording artifact in the source data, not an effect of deposits: 93% of these rows are duplicates and most are group bookings.
- The money values are in EUR, the dataset's currency.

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
│   ├── features.py        # engineered features, feature sets, preprocessor, time split, lite features
│   ├── occupancy.py       # nightly occupancy and capacity estimate
│   ├── kpis.py            # KPI tables, Sheets exports, cancellation-rate and outlier tables
│   ├── segment.py         # RFM scores, K-Means segments, profiles, stability
│   ├── rules.py           # booking baskets, Apriori / FP-Growth, package rules
│   ├── model.py           # cancellation models: tuning, calibration, leakage audit, explanations
│   ├── decision.py        # money value of acting on predictions: thresholds, sensitivity, bootstrap
│   ├── viz.py             # plot style and figures
│   ├── pipeline.py        # stages and the summary report
│   └── __main__.py        # `python -m erfp <stage>`
├── notebooks/             # 01 data & KPIs · 02 segments & packages · 03 cancellation model
├── tests/                 # pytest checks (prepare, segment, model)
├── data/raw/              # raw CSV (git-ignored) + MANIFEST.json
├── data/processed/        # parquet files (git-ignored, re-created by the pipeline)
├── outputs/
│   ├── tables/            # CSV tables (one set per stage)
│   ├── figures/           # PNG figures: eda_*, sheets_*, seg_*, rules_*, model_*
│   ├── sheets/            # CSVs for Google Sheets
│   ├── models/            # trained models (.joblib git-ignored; _meta.json kept)
│   ├── templates/         # booking_log_template.csv for hotels without booking software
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

Stages run in order, because each one reads the previous stage's output.

```bash
python -m erfp prepare             # download → clean → occupancy → KPIs → figures → summary
python -m erfp segment             # segments and package rules
python -m erfp model               # cancellation models, leakage audit, money view, lite model
pytest                             # all checks
```

Options:
- `--no-figures` skips the plots.
- `python -m erfp model --quick` does a fast smoke run with small tuning grids.

The full run takes about 2 minutes on a laptop.

## Booking-log template

`outputs/templates/booking_log_template.csv` is a one-sheet booking log for small hotels without booking software. Its columns:

- `booking_id`
- `booking_date`, `arrival_date`
- `nights`, `adults`, `children`
- `channel`: `direct`, `online_agent`, `offline_agent`, `corporate`, `group` or `other`
- `room_rate`: in the hotel's own currency
- `advance_paid`
- `status`: `stayed`, `cancelled`, or blank for future bookings

The lite cancellation model reads this format. Weekend nights follow the Bangladesh weekend: Thursday and Friday nights.

## Google Sheets dashboard

The KPI workbook is on [Google Sheets](https://docs.google.com/spreadsheets/d/1vXOvitOQvu06-6QhZyOrexKPbaBYN_HqzpMWBNrXzaY/edit?usp=sharing). An export is in `sheets/kpis.xlsx`. All 17 KPIs match the Python answer key.

## Data

Hotel Booking Demand dataset: Antonio, N., de Almeida, A., & Nunes, L. (2019). *Hotel booking demand datasets.* Data in Brief, 22, 41–49. https://doi.org/10.1016/j.dib.2018.11.126

- The data is downloaded from the TidyTuesday mirror (2020-02-11).
- The raw file is not committed. The pipeline downloads it and checks its SHA-256 against `config.yaml`.
- See the original article for licence terms.

## Team

| Name | ID | Responsibilities |
| --- | --- | --- |
| _Nurul Labib Sayeedi_ | _0152410045_ | |
| _Rubaya Tabassum_ | _0152410016_ | |
| _Ariful Ekraj Hridoy_ | _0152410013_ | |
| _Mehraj Mahmood_ | _0152410011_ | |
