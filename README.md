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
| Demand forecast | `python -m erfp forecast` | Rooms on the books by lead time, booking curves, pickup and time-series forecasts, monthly cancellation-rate forecast, seasonal recalibration, weekly demand and 13-week forward forecast | done |
| Policy tests | `python -m erfp policy` | Causal channel study (direct vs online agent), deposit evidence check, A/B test plan with power and durations, simulations (risk-score adjustment, peeking) | done |
| Price response | `python -m erfp pricing` | Naive vs within-week elasticity, robustness, price and cancellation, break-even elasticity, capacity slack, discount scenarios, packages vs discounts, pricing rules | done |
| Channel plan | — | Overbooking and channel plan (PuLP) | next |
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
| Hotel demand forecasting: on-the-books, booking curves, pickup methods, pickup regression | `forecast` · `forecast.py` |
| Time-series forecasting (seasonal naive, Holt-Winters, SARIMAX with Fourier terms, Prophet) and rolling-origin evaluation | `forecast` · `forecast.py` |
| A/B test design: power analysis, sample size, duration, guardrails, simulation, peeking | `policy` · `experiment.py` |
| Causal inference: propensity matching, weighting, doubly robust estimation, DoWhy refutation, E-value | `policy` · `causal.py` |
| Pricing analytics: log-log elasticity with two-way fixed effects, robustness and placebo, break-even elasticity, discount scenarios | `pricing` · `pricing.py` |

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

**Demand forecast** (test period Apr–Aug 2017)
- **Booking curves:** in peak season the resort already holds 79% of its final rooms 90 days before arrival; in off-season only 31%.
- **Best method at every lead time** (chosen on validation): a pickup regression on rooms already booked plus last year's same night.
  - Resort: off by 3.7, 5.5 and 6.1 rooms per night at 7, 30 and 90 days ahead (184 rooms).
  - City: off by 3.9, 7.5 and 8.7 rooms (224 rooms).
  - Last year's same night alone is off by 8.0 (resort) and 14.1 (city).
- **Classical time-series models are unstable** with under 2 years of history: SARIMAX and Prophet missed by up to 82 and 28 rooms per night.
- **Monthly cancellation rate:** last month's rate is the most reliable predictor across 12 rolling starting points.
- **Seasonal recalibration** shifts the model's probabilities to that forecast rate (method chosen without looking at test months).
  - It roughly halves the resort's error in expected cancelled rooms per night (21.3 → 10.6, bias −21 → −7).
  - It makes the city worse (13.4 → 21.8), because the city model was already calibrated.

**Policy tests**
- **Booking direct lowers cancellations.** Direct bookings cancel 20.7 points less than online-agent bookings before adjustment.
  - After matching on lead time, season, stay length, party, rate and guest history, the estimated channel effect is **8.7 points** (95% CI 7.8–9.7). Resort: 7.2, City: 10.4.
  - Placebo and refutation checks pass. An unmeasured factor would need a risk ratio of about 2.6 with both channel and cancellation to explain the effect away.
- **Value of a direct booking:** moving one booking from an online agent to direct is worth about **€98**, 21% of an average booking (saved commission plus fewer cancellations). That is the most a direct-booking perk can cost.
- **Deposits can't be judged from this data.** Only 107 "Refundable" bookings remain after removing duplicates, and "Non Refund" is a recording artifact. The deposit question needs a field experiment.
- **A/B test plan** for the resort (184 rooms):
  - Reconfirmation messages to medium- and high-risk bookings: 738 bookings per arm to detect a 10% drop, about 11 weeks.
  - Advance requests for high-risk bookings: limited by the booking-completion guardrail, about 12 weeks.
  - Direct-booking perk: needs about 21,000 website visitors per arm, using assumed traffic.
  - Using the cancellation risk score as a covariate raises power from 0.80 to 0.84 at the same sample size.
  - Checking results 30 times instead of once raises false alarms from 5% to 29%, so test length is fixed in advance.

**Price response**
- **The naive analysis is wrong.** Regressing room-nights on price gives a *positive* elasticity (+0.9 to +1.95), because hotels raise prices when demand is high.
- **Comparing room types within the same hotel and week**, the resort's elasticity is **−0.64** (95% CI −0.96 to −0.31). This is an upper bound on what a hotel-wide discount could do. The city's estimate stays positive and can't be identified.
- **The estimate is fragile.** It moves from −0.46 to −0.97 with the minimum cell size, and a placebo test fails. The report says so plainly.
- **The decision doesn't need a precise number:**
  - With a 25% cost per occupied room-night, a discount only pays if elasticity is beyond about −1.36 (10% off) to −1.43 (30% off).
  - A 10% off-season discount at the resort lowers profit by about 7% at the estimate (4–10.5% across the CI).
  - The resort is full in peak and shoulder seasons (median weekly occupancy 98% and 93%), so a discount can't sell extra rooms there at all.
  - A value-add package worth the same to the guest, costing the hotel 40% of its face value, beats the equivalent discount.
- **Pricing rules:**
  - Hold price in peak and shoulder seasons.
  - In the resort off-season, keep the price and sell packages by default, and A/B test a 10% discount before any wider one.
  - Paying 10% above the going rate raises cancellation by only 0.3 points.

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
│   ├── forecast.py        # on-the-books, booking curves, pickup and time-series forecasts, cancel-rate forecast, recalibration
│   ├── causal.py          # propensity scores, matching, weighting, balance, refutation, sensitivity
│   ├── experiment.py      # A/B test design: power, duration, simulation, peeking, analysis
│   ├── pricing.py         # demand panels, fixed-effects elasticities, robustness, break-even, discount scenarios, pricing rules
│   ├── viz.py             # plot style and figures
│   ├── pipeline.py        # stages and the summary report
│   └── __main__.py        # `python -m erfp <stage>`
├── notebooks/             # 01 data & KPIs · 02 segments & packages · 03 cancellation model · 04 demand forecast · 05 policy tests · 06 pricing
├── tests/                 # pytest checks (prepare, segment, model, forecast, policy, pricing)
├── data/raw/              # raw CSV (git-ignored) + MANIFEST.json
├── data/processed/        # parquet files (git-ignored, re-created by the pipeline)
├── outputs/
│   ├── tables/            # CSV tables (one set per stage)
│   ├── figures/           # PNG figures: eda_*, sheets_*, seg_*, rules_*, model_*, fc_*, pol_*, pr_*
│   ├── sheets/            # CSVs for Google Sheets
│   ├── models/            # trained models (.joblib git-ignored; _meta.json kept)
│   ├── templates/         # booking_log_template.csv for hotels without booking software
│   ├── logs/              # full-run logs (git-ignored)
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
python -m erfp forecast            # on-the-books, demand and cancellation-rate forecasts
python -m erfp policy              # causal channel study, deposit check, A/B test plan and simulations
python -m erfp pricing             # price response, break-even, discount scenarios, pricing rules
pytest                             # all checks
```

Options:
- `--no-figures` skips the plots.
- `--quick` (model, forecast, policy, pricing) does a fast pilot run on reduced settings and writes separate `_quick` files.

To run a stage and keep a log of its live progress:

```bash
set -o pipefail && mkdir -p outputs/logs && PYTHONUNBUFFERED=1 python -m erfp forecast 2>&1 | tee "outputs/logs/forecast_$(date +%Y%m%d_%H%M).log"
```

All six stages take about 5–7 minutes on a laptop.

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
