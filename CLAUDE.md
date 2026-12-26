# CLAUDE.md — instructions for Claude Code

This is the only instruction file for this repository. Part A holds the standing rules; Part B holds the current task. When a task is finished, the next one replaces Part B.

---

# Part A — Standing rules

## Project in one paragraph

"Empty Rooms, Full Plan" is a DS 4115 Marketing Analytics course project. It uses the Hotel Booking Demand dataset (119,390 bookings, two Portuguese hotels, arrivals Jul 2015 – Aug 2017) to build a chain of analyses: data preparation, KPIs and EDA → segmentation and package rules → cancellation model → demand forecast → policy tests (A/B design, causal deposit study) → price elasticity → channel plan (PuLP) → dashboard and app. Each stage saves outputs that later stages read. Grading rewards technique breadth, rigour, integration between stages, reproducible code and an individual viva, so every team member must be able to explain the code line by line.

## Rules

1. **Config-driven.** Every path, date, threshold, feature list and assumption comes from `config.yaml` through `erfp.config`. No hard-coded values in modules, notebooks or tests (tests may hard-code *expected results*).
2. **Organised by function, not by project stage.** Code lives in `src/erfp/` modules named for what they do. No file, folder or function is named after a stage number. Figures are prefixed by topic (`eda_`, later `seg_`, `model_`, …). Do not create new modules unless the work genuinely needs one; prefer adding a function to the module that fits. Keep the file count low.
3. **Thin orchestration.** `src/erfp/pipeline.py` runs stages; notebooks only display and explain. All logic is in the package.
4. **No leakage.** `columns.leakage` never enters a feature matrix; `columns.late` stays out of the core feature set; splits are by time (`splits`); anything fitted (scalers, encoders, category caps, models) is fitted on training data only.
5. **Raw data is read-only.** `data/raw/` is written once by the downloader; derived data goes to `data/processed/` or `outputs/`.
6. **Fast and vectorised.** pandas/numpy vectorised operations, no row-wise `apply` or Python loops over rows where a vectorised form exists; parquet for intermediate data; `groupby(..., observed=True)` with categoricals. The `prepare` stage should run in well under a minute.
7. **Readable code.** Type hints on public functions, a one-line docstring saying what each returns, descriptive names, no dead or commented-out code. `logging` (configured in `erfp.config`) instead of `print` inside the package.
8. **Deterministic.** `project.seed` everywhere randomness appears.
9. **Evidence.** Every step writes its output and logs row counts. Every stage writes its own section of `outputs/summary.md`, between `<!-- stage:NAME -->` and `<!-- /stage:NAME -->` markers, replacing that section on re-run and leaving other sections untouched.
10. **Plots.** Use `erfp.viz` helpers: consistent hotel colours, titles, labelled axes with units, value labels where useful, 150 dpi PNG in `outputs/figures/`.
11. **Tests.** One test file per stage in `tests/`. `pytest` must pass before a stage is declared done.
12. **Dependencies.** Only packages in `requirements.txt`. If a stage needs a new one, append it under a new commented section and mention it in the summary.
13. **Git.** Small logical commits with messages like `prepare: add cleaning rules with audit log`. Do **not** push; the user pushes. Never commit raw/processed data, `.venv`, secrets or large model files.
14. **Honesty.** If a result differs from an expected value in this file, do not force it. Investigate, explain the cause under "Deviations and notes" in the summary, and continue.
15. **Runs: pilot only, the user runs the full stage.** Claude Code sessions can be cut off, so never run a full stage yourself. The workflow for every new stage is:
    1. Write the code, config, tests and notebook.
    2. Run `pytest` (tests must use small data or `--quick` settings and finish in under 2 minutes in total).
    3. Run the pilot: `python -m erfp <stage> --quick`. It must finish in under 60 seconds and exercise every step on reduced data. Fix everything until the pilot is clean.
    4. Commit, then stop and hand over the exact full-run command (see Commands) for the user to run in their own terminal. Do not execute it.
    5. Do not execute notebooks in a full run either; the user executes them after the full run (command in Commands).
16. **Live progress.** Every stage prints progress that a person can follow in the terminal:
    - a header per step, `[step i/N] <name> ...`, and a closing line `[step i/N] done in X.Xs`;
    - a `tqdm` bar (stderr) around any loop that runs more than a few seconds (model grids, bootstrap, forecast origins);
    - a final line `STAGE <name> COMPLETE in X.Xs — summary written to outputs/summary.md`.
    Log lines go to the terminal and, when the user runs the full command, are saved by `tee` to `outputs/logs/` (git-ignored).

## Repository layout (target)

```
.
├── CLAUDE.md
├── README.md
├── config.yaml
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── src/erfp/
│   ├── __init__.py
│   ├── __main__.py      # `python -m erfp <stage> [options]` → pipeline.main()
│   ├── config.py
│   ├── data.py
│   ├── clean.py
│   ├── features.py
│   ├── occupancy.py
│   ├── kpis.py
│   ├── viz.py
│   ├── segment.py       # RFM scoring, clustering, profiles, stability
│   ├── rules.py         # booking baskets, Apriori / FP-Growth, package rules
│   ├── model.py         # cancellation models: training, tuning, calibration, leakage audit, explanations
│   ├── decision.py      # money value of acting on predictions: thresholds, sensitivity, bootstrap
│   ├── forecast.py      # on-the-books, booking curves, pickup and time-series forecasts, cancel-rate forecast, recalibration
│   └── pipeline.py
├── notebooks/
│   ├── 01_data_kpis_eda.ipynb
│   ├── 02_segments_and_packages.ipynb
│   ├── 03_cancellation_model.ipynb
│   └── 04_demand_forecast.ipynb
├── tests/
│   ├── test_prepare.py
│   ├── test_segment.py
│   ├── test_model.py
│   └── test_forecast.py
├── data/
│   ├── raw/             hotel_bookings.csv (ignored), MANIFEST.json, .gitkeep
│   └── processed/       bookings_clean.parquet, occupancy_nightly.parquet, segments.parquet, predictions.parquet,
│                        otb.parquet, predictions_seasonal.parquet (ignored), .gitkeep
├── outputs/
│   ├── tables/          prepare: audit_raw, cleaning_log, cancel_rates, outliers, feature_sets, split_sizes
│   │                    segment: seg_k_selection, segment_profiles, segment_stability, segment_vs_market,
│   │                             rfm_summary, rules_sweep, rules_general, rules_upsell, rules_by_group, packages,
│   │                             segment_by_hotel, package_segments
│   │                    model:   model_* tables (see the model stage)
│   │                    forecast: fc_* tables (see the forecast stage)
│   ├── figures/         eda_01…eda_13, sheets_*, seg_01…seg_06, rules_01…rules_03, model_01…model_12, fc_01…fc_08 (.png)
│   ├── sheets/          kpi_monthly.csv, occupancy_monthly.csv, channel_assumptions.csv,
│   │                    capacity.csv, kpi_check.csv
│   ├── templates/       booking_log_template.csv (for hotels without booking software)
│   ├── logs/            full-run logs written by tee (git-ignored; keep .gitkeep)
│   └── summary.md
├── outputs/models/      segmenter.joblib, cancel_model.joblib, cancel_model_lite.joblib, cancel_model_meta.json (ignored; re-created by the pipeline)
└── sheets/              kpis.xlsx (exported Google Sheets workbook)
```

## Commands

```bash
source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python -m erfp prepare [--force-download] [--no-figures]
python -m erfp segment [--no-figures]
python -m erfp model [--no-figures] [--quick]
python -m erfp forecast [--no-figures] [--quick]
pytest
jupyter nbconvert --to notebook --execute --inplace notebooks/<notebook>.ipynb
```

Full-run command handed to the user (one stage; replace `<stage>`; run from the repo root with the venv active):

```bash
set -o pipefail && mkdir -p outputs/logs && PYTHONUNBUFFERED=1 python -m erfp <stage> 2>&1 | tee "outputs/logs/<stage>_$(date +%Y%m%d_%H%M).log" \
  && pytest \
  && jupyter nbconvert --to notebook --execute --inplace notebooks/<notebook>.ipynb
```

## Completed stages

- `prepare` (data preparation, KPIs, EDA): done and verified — 119,208 clean rows; capacity 184 / 224; Google Sheets KPI check all OK. Do not change its outputs unless Part B asks.
- `segment` (guest segmentation and package rules): done — k = 5 (mean seed ARI 0.998); five behaviour-based segments (early-planning long stays, weekday short stays, weekend breaks, last-minute direct & corporate, family holidays); 3 packages (one per upsell item: half board, parking, high requests); Apriori = FP-Growth; `segments.parquet` 119,208 rows; Resort-only profiles and revenue shares (sum to 1). Season bug fixed (YAML `off` quoted; config rejects boolean keys). Do not change its outputs unless Part B asks.
- `model` (cancellation model): done — honest test AUC rate table 0.683 / logreg 0.835 / random forest 0.837 / LightGBM 0.843. Leakage audit: random split +0.054 vs honest and +0.050 vs honest_dedup (main leak is time, not duplicates; duplicates also lift the honest score, 0.844 vs 0.795); with country +0.041; target leak 1.00. Money view (assumed recovery 0.30, friction 0.15): AUC ranking did not predict money ranking — LightGBM's significantly higher AUC earned no more than logreg (+€16.7k for logreg, CI includes 0); logreg vs random forest differ by €34.6k at near-equal AUC. Final model = random forest (clear validation winner, 87% of resamples); the ranking flipped on test because the winter validation window does not represent summer. Resort risk bands low/medium/high cancel 17% / 54% / 73%. Lite model (rate_index, currency-free; advance_paid excluded) calibrated AUC 0.698, keeps 82% of the full model's value. Resort summer under-prediction (27.5% predicted vs 35.1% actual) is a known gap for the forecast stage. `predictions.parquet` 119,208 rows; 77 tests pass. Do not change its outputs unless Part B asks.

## Data facts (verified on the raw file)

- 119,390 rows × 32 columns; SHA-256 in `config.yaml`.
- pandas reads the literal string `NULL` as missing: `agent` 16,340 missing, `company` 112,593, `country` 488, `children` 4.
- `is_canceled = 1` covers `Canceled` (43,017) and `No-Show` (1,207) in `reservation_status`.
- 31,994 exact duplicate rows (likely group bookings entered as identical lines): real rooms, keep and flag them.
- 180 bookings have zero guests; one ADR is negative; one ADR is 5,400; 1,959 have ADR = 0; 715 have zero nights.
- Each row is treated as one room (the data has no room-count column).
- Cancellation rate drifts upward over time: train 36.2%, valid 33.5%, test 41.2% (by arrival date).
- `deposit_type = Non Refund` (14,586 rows) cancels 99.4%. This is a recording artifact, not guest behaviour: 93% of these rows are exact duplicates, 63% are Groups and 88% are City Hotel. Never describe it as "taking a deposit raises cancellations".
- `country = PRT` bookings cancel 57% vs 24% for all other countries. Country is often confirmed only at check-in, so it is treated as unsafe for prediction (it is outside the core feature set).
- Our arrival dates match the real calendar (1 Jul 2015 = Wednesday). The source's `stays_in_weekend_nights` counts the Sunday and Monday nights of the recorded dates; keep that rule only when rebuilding features from the dataset. Template inputs use `lite.template_weekend_nights` (Bangladesh: Thursday and Friday nights).
- Money values are in EUR (the dataset's currency). Anything fed by a hotel's own data must be currency-free (e.g. `rate_index` = rate ÷ typical rate).

---




# Part B — Current task: demand forecast (stage `forecast`)

Follow Rule 15: build, test, run the **pilot only**, commit, then hand over the full-run command. When finished, reply with the report in B12.

## B1. Goal

A resort manager needs to know, weeks ahead, **how many rooms will actually be occupied** and **how many booked rooms will cancel**. This stage answers both questions with the Week 7 techniques (time series and forecasting). It also fixes the known gap from the model stage: resort cancellations were under-predicted in summer (27.5% predicted vs 35.1% actual).

1. **Net demand forecast:** rooms occupied per night (stayed bookings), forecast at several lead times (7–90 days before the night). Methods:
   - hotel booking-curve methods: pickup and a pickup regression
   - classical time-series models: Holt-Winters, SARIMAX with Fourier terms, Prophet
   - simple baselines
2. **Monthly cancellation-rate forecast** per hotel, evaluated over many rolling origins.
3. **Seasonal recalibration:** shift the cancellation model's probabilities so that each month's average matches the forecast rate. Then check whether expected cancelled rooms per night get closer to reality.
4. **Weekly demand table:** input for the channel plan, plus a 13-week forward forecast beyond the data for the app demo.

## B2. Key idea: "on the books" (read before coding)

For a target night `n` and a lead time `L` days, **rooms on the books** `otb_L(n)` = bookings covering night `n` that were made at least `L` days before `n` and had **not yet been cancelled** `L` days before `n`.

- The booking date is `arrival_date − lead_time`. Each night of a stay has its own lead: `n − booking_date`.
- The cancellation date is `reservation_status_date` for cancelled bookings. That column is banned as a *model feature* (`columns.leakage`), but here it is used correctly: we reconstruct what the hotel knew on each past day, counting only cancellations dated on or before the as-of day. Put this reasoning in a code comment and in the summary.
- A booking cancelled *after* the as-of day still counts as on the books at that day.
- No-shows (`is_canceled = 1`, status date on or after arrival) count as on the books for every `L ≥ 1`.
- `final(n)` = stayed rooms on night `n`, which equals `otb_0(n)`. A test asserts this.

The **booking curve** is `otb_L / final` as `L` goes from 90 to 0. **Pickup** is `final − otb_L`: the rooms still to come.

## B3. Setup

1. Append to `requirements.txt`, then install:

   ```
   # ---- demand forecast ----
   statsmodels>=0.14
   prophet>=1.1
   tqdm>=4.66
   ```

   If `prophet` cannot be imported, the stage must still run. Skip Prophet, log a warning and record it under "Deviations and notes".

2. Add `outputs/logs/.gitkeep`. `*.log` is already git-ignored.

3. Append this block to `config.yaml` exactly. Quote any string YAML could read as a boolean.

   ```yaml
   forecast:
     leads: [7, 14, 30, 60, 90]        # days before the night when the forecast is made
     planning_lead: 30                 # lead used for the weekly table that feeds the channel plan
     last_year_lag_days: 364           # same weekday one year earlier
     pickup_history_weeks: 8           # additive/multiplicative pickup: last N realized same-weekday nights
     windows:                          # by target night
       valid: {fit_end: "2016-12-31", start: "2017-01-01", end: "2017-03-31"}
       test:  {fit_end: "2017-03-31", start: "2017-04-01", end: "2017-08-31"}
     clip_to_capacity: true            # forecasts clipped to [0, capacity] per hotel
     booking_methods: [otb_only, seasonal_naive, additive_pickup, multiplicative_pickup,
                       seasonal_pickup, pickup_regression]
     ts_methods: [seasonal_naive, holt_winters, sarimax_fourier, prophet]
     holt_winters: {trend: "add", damped_trend: true, seasonal: "add", seasonal_periods: 7}
     sarimax: {order: [1, 0, 1], seasonal_order: [1, 0, 1, 7], fourier_terms: 3, maxiter: 200}
     prophet: {yearly_seasonality: true, weekly_seasonality: true, daily_seasonality: false,
               interval_width: 0.8}
     forward: {start: "2017-09-01", weeks: 13}

   cancel_rate:
     methods: [model_mean, last_month, seasonal_naive, seasonal_trend]
     trend_window_months: 3            # seasonal_trend = same month last year x (last 3 months / same 3 months a year earlier)
     horizons: [1, 3]                  # months between the last fully known month and the target month
     origins: {start: "2016-09", end: "2017-08"}   # target months evaluated (need 14 months of history)
     recalibration:
       method: seasonal_trend          # forecast used as the target monthly mean
       horizon: 1
       weights: [0.0, 0.5, 1.0]        # 0 = no change, 1 = full shift to the forecast rate
       default_weight: 1.0             # decided in advance; all weights are reported
   ```

## B4. `src/erfp/forecast.py` — required public API

All functions are vectorised (Rule 6). The as-of logic must use array operations on the expanded nights, never a Python loop per night.

```python
def on_the_books(df: pd.DataFrame, leads: list[int]) -> pd.DataFrame
    """Return one row per hotel x night in the occupancy window with final and otb_<L> for every lead."""

def booking_curve(otb: pd.DataFrame, leads: list[int], by: list[str]) -> pd.DataFrame
    """Return mean otb_L / final (and mean pickup) per lead and group (hotel, season)."""

def booking_forecasts(otb: pd.DataFrame, lead: int, fit_end, start, end, capacity: dict) -> pd.DataFrame
    """Return forecasts for target nights in [start, end] made `lead` days ahead, one column per booking method:
    otb_only            = otb_L
    seasonal_naive      = final 364 days earlier
    additive_pickup     = otb_L + mean(final - otb_L) over the last N realized same-weekday nights (realized by the as-of day)
    multiplicative_pickup = otb_L x sum(final) / sum(otb_L) over the same nights (ratio of sums, never mean of ratios)
    seasonal_pickup     = otb_L + (final - otb_L) of the same night 364 days earlier
    pickup_regression   = linear regression of final on otb_L, last-year final and weekday dummies,
                          fitted on nights <= fit_end that have last-year values
    Forecasts are clipped to [0, capacity]."""

def ts_forecasts(series: pd.Series, fit_end, start, end, methods: list[str]) -> pd.DataFrame
    """Fit each time-series method on nights <= fit_end and forecast every night in [start, end] (fixed origin).
    Return point forecasts plus the 80% interval where the method provides one. Log fit time per method."""

def score(actual, forecast) -> dict
    """Return MAE, RMSE, WAPE (sum |e| / sum actual), bias (mean e) and n, ignoring nights with missing forecasts."""

def monthly_cancel_rates(df, predictions) -> pd.DataFrame
    """Return per hotel x arrival month: actual cancel rate, bookings, and mean calibrated model probability."""

def cancel_rate_forecasts(monthly: pd.DataFrame, horizons, origins, methods, trend_window) -> pd.DataFrame
    """For every target month and horizon h, forecast the rate using only months <= target - h:
    model_mean (the model's own monthly average), last_month, seasonal_naive (same month last year),
    seasonal_trend (last year x recent-trend ratio)."""

def recalibrate(p: np.ndarray, groups: pd.Series, target_by_group: pd.Series, weight: float) -> np.ndarray
    """Shift probabilities on the logit scale, separately per group, so each group's mean equals
    mean(p) + weight * (target - mean(p)). Root-find the shift (scipy brentq); ranking within a group is unchanged."""

def nightly_cancel_check(df, p: np.ndarray, mask) -> pd.DataFrame
    """Return per hotel x night: expected cancelled rooms (sum of p over bookings covering the night) and actual."""

def weekly_demand(forecast_nights: pd.DataFrame, actual: pd.DataFrame, capacity: dict) -> pd.DataFrame
    """Return per hotel x week (Mon-Sun): forecast and actual room-nights, capacity room-nights, forecast occupancy."""

def forward_forecast(series: pd.Series, start, weeks: int, method: str) -> pd.DataFrame
    """Return daily and weekly forecasts with 80% intervals beyond the data end (no on-the-books data exists there)."""
```

Notes:
- Capacity comes from the prepare stage's capacity table (184 Resort / 224 City), read through config paths. Do not recompute it.
- `pickup_regression`: write the fitted coefficients per lead and hotel to a table, so the viva can explain them.
- Use the method chosen on the **valid** window (lowest MAE per hotel and lead) as the "selected" method, then report test scores for every method. Do not choose on test.

## B5. The `forecast` stage (in `pipeline.py`, registered as `forecast`)

`run_forecast(figures=True, quick=False)` stays short, prints progress per Rule 16, and runs these 10 steps:

1. **Load:** clean bookings and capacity (and `predictions.parquet` for the cancellation part). If an input is missing, raise an error naming the stage to run first.
2. **On the books:**
   - build `otb.parquet`
   - assert `otb_0 == final` for every night
   - build the booking curves by hotel × season
3. **Booking-method forecasts:** for each lead, on valid and on test. Record the selected method per hotel × lead (from valid).
4. **Time-series forecasts:** fixed origin, valid and test windows, both hotels (tqdm over hotel × method). Daily series = `final` per night.
5. **Monthly cancellation rates:** rolling-origin forecasts for every target month in `cancel_rate.origins` and every horizon. Score each method over all origins, and separately over the test months (Apr–Aug 2017).
6. **Recalibration** for the test-period bookings with `cancel_rate.recalibration`:
   - Groups are hotel × arrival month.
   - The target comes from the forecast made `horizon` months ahead.
   - For each weight, report per hotel: nightly expected-vs-actual cancelled rooms (MAE, bias), Brier and AUC.
   - Write `predictions_seasonal.parquet` with columns: `booking_id`, `p_cal`, `p_seasonal_w0`, `p_seasonal_w05`, `p_seasonal_w1`, `p_seasonal` (= default weight). Test rows only.
   - Do **not** modify `predictions.parquet`.
7. **Weekly demand table:** test weeks, made at `planning_lead` with the selected method.
8. **Forward forecast:** 13 weeks from 2017-09-01 per hotel. Use the time-series method with the best test MAE among those that give intervals, and say so. On-the-books methods cannot be used there, because the data has no bookings for later arrivals.
9. **Figures, tables, summary.**
10. Final line: `STAGE forecast COMPLETE in X.Xs — summary written to outputs/summary.md`.

### `--quick` pilot (must finish in under 60 seconds)

- Resort Hotel only; leads `[7, 30]`
- Skip Prophet; SARIMAX with `maxiter: 20`
- Cancel-rate origins limited to 2017-04 … 2017-08; one recalibration weight (the default)
- Figures skipped
- Write outputs with a `_quick` suffix (`outputs/tables/fc_*_quick.csv`, no summary section), so a pilot never overwrites full-run results

### Expected results (from a prototype; investigate, don't force, if yours differ a lot)

| Check | Expected |
| --- | --- |
| `otb_0 == final` | exact, every night |
| Mean stayed rooms per night (whole window) | City ≈ 172, Resort ≈ 151 |
| Mean on the books, City (lead 7 / 30 / 90) | ≈ 162 / 143 / 97 |
| Mean on the books, Resort (lead 7 / 30 / 90) | ≈ 138 / 124 / 95 |
| Test MAE, rooms per night, `pickup_regression`, Resort (lead 7 / 30 / 90) | ≈ 4 / 7 / 7 |
| Test MAE, `pickup_regression`, City (lead 7 / 30 / 90) | ≈ 5 / 12 / 23 |
| Test MAE, `seasonal_naive` | Resort ≈ 8, City ≈ 14 (no lead dependence) |
| Test MAE, `additive_pickup` (8 recent weeks) | ≈ 5 at lead 7, but worse than `otb_only` beyond 30 days: recent weeks are from another season |
| Test MAE, `multiplicative_pickup` | can explode at long leads; report it, it is a known weakness |
| Time-series models, fixed origin, test | Holt-Winters ≈ 11–13. SARIMAX and Prophet are unstable with under 2 years of history (prototype: SARIMAX City ≈ 46, Prophet Resort ≈ 28). Prophet warns that yearly seasonality is under-identified; record this |
| Monthly cancel-rate MAE, test months, h = 1 | model_mean 0.049, last_month 0.038, seasonal_naive 0.050, seasonal_trend 0.034 |
| Recalibration, weight 1, Resort | nightly MAE 21.3 → ≈ 10, bias −21 → ≈ −2.5 |
| Recalibration, weight 1, City | nightly MAE 13.4 → ≈ 19 (worse), bias −9.6 → ≈ −1 |
| Recalibration, weight 0.5 | Resort ≈ 12.6, City ≈ 14.4 |
| AUC after recalibration | about unchanged (≈ 0.837 → 0.833); only month-level shifts change the ranking across months |

How to read the recalibration result: the fix helps where the seasonal swing is large (the resort) and can add noise where the model was already calibrated (the city). Say this plainly in the summary. The default weight was fixed in advance; the channel plan decides per hotel later.

## B6. Figures (`outputs/figures/`, via `erfp.viz`)

| File | Content |
| --- | --- |
| `fc_01_booking_curves.png` | Share of final rooms already on the books vs days before arrival (90 → 0), per hotel, one line per season |
| `fc_02_error_by_lead.png` | Test MAE vs lead per booking method, one panel per hotel, `seasonal_naive` as a flat reference line |
| `fc_03_resort_test_forecast.png` | Resort, Apr–Aug 2017: actual stayed rooms vs `otb_30`, selected method at lead 30, and `seasonal_naive`, with the capacity line |
| `fc_04_ts_models.png` | Fixed-origin time-series forecasts vs actual per hotel (test window), with 80% intervals where available |
| `fc_05_cancel_rate_monthly.png` | Actual monthly cancel rate per hotel with h = 1 forecasts (model_mean, seasonal_naive, seasonal_trend) over all origins |
| `fc_06_recalibration_nightly.png` | Resort test nights: actual cancelled rooms vs expected before and after recalibration (default weight) |
| `fc_07_weekly_demand.png` | Test weeks: forecast vs actual room-nights per hotel with capacity, i.e. the channel plan's input |
| `fc_08_forward_forecast.png` | 13-week forward forecast per hotel with 80% interval, the last 12 weeks of actuals, and capacity |

## B7. Tables and data

`outputs/tables/`:
- `fc_booking_curve.csv`
- `fc_valid_scores.csv`
- `fc_selected_methods.csv`
- `fc_test_scores.csv` (hotel × lead × method: MAE, RMSE, WAPE, bias, n)
- `fc_regression_coefficients.csv`
- `fc_ts_scores.csv` (with fit seconds)
- `fc_cancel_rate_forecasts.csv`
- `fc_cancel_rate_scores.csv`
- `fc_recalibration.csv`
- `fc_weekly_demand.csv`
- `fc_forward_forecast.csv`

`data/processed/`:
- `otb.parquet`
- `predictions_seasonal.parquet`

## B8. Summary section (stage `forecast`)

Write it with `write_summary_section("forecast", ...)`. Sections:

1. Run info and timing per step
2. **On the books:** what it means; why `reservation_status_date` is allowed here; the `otb_0 == final` check; mean on-the-books by lead
3. Booking curves (one paragraph: how far ahead each hotel fills)
4. Booking-method results: selected method per hotel × lead (valid), test score table, one plain sentence on which method to trust at which lead
5. Time-series results, with the short-history caveat
6. Monthly cancellation-rate forecast: scores over all origins and test months, by horizon
7. Recalibration: table per weight × hotel; plain reading (helps the resort, not the city); the default weight
8. Weekly demand table (test) and forward forecast (method used and why)
9. Hand-off:
   - `fc_weekly_demand.csv` and `fc_forward_forecast.csv` go to the channel plan and the app
   - `predictions_seasonal.parquet` goes to overbooking
   - the `cancel_rate` forecasts go to the app's "next months" view
10. Figures (list every file)
11. Deviations and notes

## B9. Notebook and tests

**`notebooks/04_demand_forecast.ipynb`** displays and explains only, in this order:
- on the books, then booking curves, then methods by lead, then time-series models, then the cancel-rate forecast, then recalibration, then weekly and forward forecasts

**Do not execute it** (Rule 15). The user runs it after the full run.

**`tests/test_forecast.py`**, on small synthetic data or a sample; total under 30 seconds:
1. `on_the_books`: a hand-made 4-booking example (one stays, one cancels 10 days before, one cancels after the as-of day, one no-show) gives the expected `otb_L` for L = 0, 7, 14.
2. `otb_0 == final` on a real-data sample.
3. Gross bookings on the books (before subtracting cancellations) never increase as L grows. With cancellations subtracted, `otb_L` need not be monotone; say so in a comment.
4. `seasonal_naive` equals `final` 364 days earlier.
5. `multiplicative_pickup` uses a ratio of sums: a zero `otb` in history gives no infinity or NaN.
6. Forecasts are clipped to [0, capacity].
7. Additive pickup only uses nights realized on or before the as-of day (construct a case where using a future night would change the answer).
8. `score` matches a hand-computed example (MAE, WAPE, bias).
9. `cancel_rate_forecasts` with horizon h never uses months later than target − h.
10. `recalibrate`: weight 0 returns p unchanged; weight 1 makes each group's mean equal the target (±1e-6); the ranking within each group is unchanged; all values lie in (0, 1).
11. `weekly_demand`: the sum of daily forecasts equals the weekly forecast.
12. The `--quick` pilot writes only `_quick` files and leaves full-run outputs untouched.

## B10. Commit plan (do not push)

1. `forecast: add config, dependencies and logs folder`
2. `forecast: add on-the-books and booking curves`
3. `forecast: add booking-method and time-series forecasts`
4. `forecast: add cancel-rate forecast and recalibration`
5. `forecast: add weekly demand and forward forecast`
6. `forecast: add live progress output (step headers, tqdm)`
7. `forecast: add figures`
8. `forecast: add stage, tests, notebook and summary`

Do not update "Completed stages" yet. That happens after the full run has been checked.

## B11. Hand-over

After the pilot is clean and committed, stop. Do not run the full stage or execute the notebook. Print this command for the user, exactly, filled in:

```bash
set -o pipefail && mkdir -p outputs/logs && PYTHONUNBUFFERED=1 python -m erfp forecast 2>&1 | tee "outputs/logs/forecast_$(date +%Y%m%d_%H%M).log" \
  && pytest \
  && jupyter nbconvert --to notebook --execute --inplace notebooks/04_demand_forecast.ipynb
```

Also give an estimate of the full-run time based on the pilot timings.

## B12. Report (reply with this)

1. `pytest` result and run time.
2. Pilot result: every step's time, and the pilot numbers (labelled **pilot**, Resort only): mean on the books at leads 7/30, test MAE per booking method at leads 7/30, Holt-Winters and SARIMAX test MAE, cancel-rate MAE per method at h = 1, recalibration MAE and bias at the default weight.
3. Any differences from the expected values, with causes.
4. Commits.
5. The exact full-run command (B11) and the time estimate.

### Acceptance checklist (pilot stage)

- [ ] `pytest` passes (all stages, under 2 minutes)
- [ ] `python -m erfp forecast --quick` runs end to end in under 60 s, prints step headers and tqdm bars, and writes only `_quick` files
- [ ] `otb_0 == final` asserted in the stage
- [ ] No full run executed; notebook not executed
- [ ] Full-run command and time estimate handed over
