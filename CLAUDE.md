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
│   ├── causal.py        # observational effects: propensity scores, matching, weighting, balance, refutation, sensitivity
│   ├── experiment.py    # A/B test design: power, duration, simulation, peeking, analysis
│   ├── pricing.py       # price response: demand panels, fixed-effects elasticities, robustness, break-even, discount scenarios
│   └── pipeline.py
├── notebooks/
│   ├── 01_data_kpis_eda.ipynb
│   ├── 02_segments_and_packages.ipynb
│   ├── 03_cancellation_model.ipynb
│   ├── 04_demand_forecast.ipynb
│   ├── 05_policy_tests.ipynb
│   └── 06_pricing.ipynb
├── tests/
│   ├── test_prepare.py
│   ├── test_segment.py
│   ├── test_model.py
│   ├── test_forecast.py
│   ├── test_policy.py
│   └── test_pricing.py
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
│   │                    policy:  pol_* tables (see the policy stage)
│   │                    pricing: pr_* tables (see the pricing stage)
│   ├── figures/         eda_01…eda_13, sheets_*, seg_01…seg_06, rules_01…rules_03, model_01…model_12, fc_01…fc_08, pol_01…pol_09, pr_01…pr_08 (.png)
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
python -m erfp policy [--no-figures] [--quick]
python -m erfp pricing [--no-figures] [--quick]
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
- `forecast` (demand forecast): done — on-the-books rebuilt per night and lead (otb_0 == final). Booking curves: Resort holds 79% of final rooms 90 days out in peak season vs 31% off-season. Selected method on valid = pickup_regression (8 of 10 hotel × lead cells). Test MAE rooms/night, pickup_regression: Resort 3.7 / 5.5 / 6.1 and City 3.9 / 7.5 / 8.7 at leads 7 / 30 / 90; seasonal_naive Resort 8.0, City 14.1. Time-series models unstable with < 2 years of history (Holt-Winters ≈ 11–13; SARIMAX and Prophet up to 82 / 28; SARIMAX differs across machines). Monthly cancel-rate forecast: last_month is the steady winner on non-test origins (0.036 / 0.041 / 0.038 train / valid / test months, h = 1); model_mean only scored on test (0.049). Recalibration target chosen on non-test origins = last_month (the earlier seasonal_trend choice was test-informed); weight 1: Resort nightly MAE 21.3 → 10.6, bias −21.1 → −7.2; City 13.4 → 21.8 (worse). Forward 13-week forecast uses Prophet, clipped to capacity (per-hotel choice planned for the app). 91 tests pass. Outputs: `otb.parquet`, `predictions_seasonal.parquet`, `fc_weekly_demand.csv`, `fc_forward_forecast.csv`. Do not change its outputs unless Part B asks.
- `policy` (policy tests): done — channel study (de-duplicated, No Deposit, Direct vs Online TA; 63,285 bookings, 11,764 direct): raw gap −20.7 points; matched ATT −8.7 (CI −9.7 to −7.8), IPW ATT −8.3, AIPW ATE −14.5; Resort −7.2, City −10.4; max |SMD| 0.67 → 0.035; E-value 2.57. Placebos pass (DoWhy with backdoor.linear_regression ≈ 0; own permutation placebo on IPW ATT ≈ 0); DoWhy's placebo breaks with propensity weighting (recorded). Channel value: moving one booking to direct is worth ≈ €98 (21% of booking value; commission 0.18, resale share 0.30 assumed). Deposits: Refundable only 107 after de-duplication (not decision-grade); Non Refund is a recording artifact (1,037 of 14,586 left after de-duplication), never decision-grade → deposit effect needs a field experiment. Test plan (resort, 184 rooms): reconfirmation 738 per arm at 10% (≈ 11 weeks); advance request guardrail-bound (653 per arm, ≈ 12 weeks); direct perk 21,067 visitors per arm at +20% (≈ 21 weeks, assumed traffic). Risk-score adjustment: power 0.80 → 0.84 at n = 738. Peeking: 1 / 10 / 30 looks → 5% / 20% / 29% false positives. 106 tests pass. Do not change its outputs unless Part B asks.
- `pricing` (price response): done — sample 84,548 bookings (de-duplicated, no Non Refund, ADR > 0, nights ≥ 1). Naive hotel × week elasticity +0.89 / +1.17 / +1.95 (prices follow demand). Within-week room-type panel: Resort −0.64 (CI −0.96 to −0.31), City +0.82 (not identified); Resort by season off −0.74 (CI includes 0), peak −0.09, shoulder −0.19 (not significant; resort usually full). Fragile: min-cell 5 / 10 / 20 → −0.46 / −0.64 / −0.97; placebo coefficient on next week's price −0.69 (fails). Paying 10% above the going rate → +0.31 points cancellation. Break-even elasticity (cost share 0.25) −1.36 / −1.39 / −1.43 for 10 / 20 / 30% off. Capacity binds for Resort peak (median occupancy 98%) and shoulder (93%), City peak (94%) and shoulder (90%). Resort off-season 10% discount → profit −7% at the estimate (−4% to −10.5% over the CI). Package (10% value, 40% cost) beats the same-value discount (0.759 vs 0.695 profit per room-night). Rules: hold price where capacity binds; Resort off-season "uncertain — packages by default, A/B test a 10% discount first"; City off-season not identified. Known leftover: pr_05 heatmap lost its row labels. 117 tests pass. Do not change its outputs unless Part B asks.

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






# Part B — Current task

None. The next stage's instructions will be added here. Until then, do not start new stages or change existing outputs.
