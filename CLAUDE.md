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






# Part B — Current task: price response (stage `pricing`)

Follow Rule 15: build, test, run the **pilot only**, commit, then hand over the full-run command. When finished, reply with the report in B11.

## B0. Small carry-over fixes to the `policy` stage (do these first, one commit)

1. Summary wording: "About -12 of the 21-point raw gap…" → "About 12 of the 21-point raw gap…". Never print a minus sign in front of a size of gap.
2. Explain the DoWhy estimate next to the matched result, in one sentence: "DoWhy's linear-regression estimate (−11.4 points) averages over all bookings, so it sits between the effect for direct bookers (ATT, −8.7) and for everyone (ATE, −14.5)."
3. Seed DoWhy's refuters (`random_seed=project.seed` where the refuter accepts it), so refutation results are identical on every run.

## B1. Goal

A resort manager's most common question is **"should we discount to fill rooms?"** This stage answers it with the Week 10 techniques (pricing analytics and elasticity regression). The answer must be honest about what hotel data can and cannot show.

1. **Why naive elasticity is wrong.** Hotels raise prices when demand is high, so a naive regression of room-nights on price finds a *positive* slope. Show this, then show that seasonal fixed effects do not fix it.
2. **Within-week relative-price elasticity.** Compare room types in the **same hotel and the same week** (two-way fixed effects: hotel × week and hotel × room type), by hotel and season.
   - This measures how bookings shift between room types when one type is priced higher relative to the others.
   - That substitution response is an **upper bound** on how much extra demand a hotel-wide discount could create, since guests can switch room types more easily than they switch hotels.
3. **Robustness:**
   - sensitivity to the minimum cell size
   - a placebo test with next week's price
   - the market-segment panel, which still reflects prices following demand
   - Report failures plainly.
4. **Price and cancellation.** Do guests who paid more than the going rate for the same stay cancel more?
5. **Decision rule that does not need a precise elasticity:**
   - the **break-even elasticity** a discount must beat to raise profit, given a cost per occupied room-night
   - the **capacity slack** per hotel and season
   - discount scenarios
   - **value-add packages vs price cuts**
   - Output a pricing rule per hotel × season.

## B2. Setup

1. Append to `requirements.txt`, then install:

   ```
   # ---- pricing ----
   pyfixest>=0.30
   ```

2. Append this block to `config.yaml` exactly. Quote any string YAML could read as a boolean.

   ```yaml
   pricing:
     sample:
       exclude_duplicates: true
       exclude_deposit_types: ["Non Refund"]   # recording artifact
       min_adr: 0.01                           # drop complimentary stays
       min_nights: 1                           # drop day-use rows
     week:
       freq: "W-SUN"                           # Monday-Sunday weeks by arrival date
       season_from: week_start                 # a week's season = season of its Monday (never split a week)
     quantity: room_nights                     # total_nights summed per cell
     price: mean_adr                           # mean ADR per cell
     naive_models:                             # hotel x week panel
       - {name: pooled,        formula: "lq ~ lp + C(hotel)"}
       - {name: month_fe,      formula: "lq ~ lp + C(hotel):C(month) + C(year)"}
       - {name: week_of_year_fe, formula: "lq ~ lp + C(hotel):C(week_of_year) + C(year)"}
     panel:
       dimension: reserved_room_type           # main within-week comparison
       min_cell_bookings: 10                   # a hotel x room type x week cell needs >= 10 bookings
       fixed_effects: [hotel_week, hotel_dimension]
       cluster: hotel_week
       by_hotel: true
       by_season: true                         # lp x season interaction (resort and city separately)
     robustness:
       min_cell_grid: [5, 10, 20]
       placebo_next_week_price: true
       market_segment_panel: true              # same design with market_segment instead of room type
     price_cancel:
       cell: [hotel, week, reserved_room_type] # going rate = mean log ADR within this cell
       controls: [log_lead_time, total_nights, adults, children]
       fixed_effects: [cell, market_segment, customer_type]
       report_price_change: 0.10               # report the effect of paying 10% above the going rate
     economics:
       cost_share_of_adr: 0.25                 # ASSUMED variable cost of an occupied room-night (cleaning, utilities, amenities)
       cost_share_grid: [0.20, 0.25, 0.30]
       discounts: [0.10, 0.20, 0.30]
       elasticity_scenarios: [-0.5, -1.0, -1.5, -2.0]   # added to the estimated values and CI bounds
       capacity_binding_occupancy: 0.90        # median weekly occupancy at or above this = no spare rooms to sell
       baseline_year: 2016                     # weekly room-nights and ADR for the scenarios
       package:
         value_share: 0.10                     # package worth 10% of the room rate to the guest (e.g. half board)
         cost_share_of_value: 0.40             # ASSUMED: the hotel pays 40% of the package's face value
   ```

## B3. `src/erfp/pricing.py` — required public API

Use `pyfixest` for all fixed-effects models (`feols`, cluster-robust SEs). Use `statsmodels` OLS with HC1 SEs for the naive models.

```python
def pricing_sample(df, cfg) -> pd.DataFrame
    """Return bookings after the sample filters, with week (Monday start), week_of_year, month, year,
    and the season of the week's Monday."""

def demand_panel(sample, keys: list[str], min_cell: int) -> pd.DataFrame
    """Aggregate to cells: Q = room-nights, P = mean ADR, n = bookings; keep cells with n >= min_cell;
    add lq = log Q and lp = log P."""

def naive_elasticities(panel_hw, models: list[dict]) -> pd.DataFrame
    """Fit each naive formula on the hotel x week panel; return name, elasticity, SE, CI, n."""

def panel_elasticity(panel, by_hotel: bool, by_season: bool) -> pd.DataFrame
    """lq ~ lp | hotel_week + hotel_dimension, clustered by hotel_week; overall, per hotel, and per hotel x season
    (lp x season). Return scope, elasticity, SE, CI, n cells, n weeks."""

def robustness(sample, cfg) -> pd.DataFrame
    """Resort and City: elasticity for each min_cell in the grid; placebo with next week's own price
    (lp_next for the same hotel x room type; it should be about 0); the market-segment panel."""

def price_cancel_effect(sample, cfg) -> dict
    """Linear probability model: is_canceled ~ rel_price + controls | FE, clustered by cell, where
    rel_price = log ADR minus the mean log ADR of the cell. Return the coefficient, SE and the effect
    in points of paying report_price_change above the going rate. Also return binned means for a figure."""

def break_even_elasticity(discount: float, cost_share: float) -> float
    """Elasticity at which a discount leaves profit unchanged with constant elasticity:
    (1-d)^e * ((1-d) - c) = 1 - c  =>  e* = ln((1-c)/((1-d)-c)) / ln(1-d)."""

def capacity_slack(occupancy_weekly, capacity, threshold) -> pd.DataFrame
    """Per hotel x season: median and 90th-percentile weekly occupancy, share of weeks at or above threshold,
    and whether capacity binds."""

def discount_scenarios(weekly, capacity, discounts, elasticities, cost_share) -> pd.DataFrame
    """Per hotel x season x discount x elasticity: room-nights after = min(Q (1-d)^e, capacity room-nights);
    revenue and profit change vs no discount (profit per room-night = ADR (1-d) - c ADR0)."""

def package_vs_discount(value_share, cost_share_of_value, cost_share, elasticity) -> pd.DataFrame
    """Same perceived value to the guest, so the same demand response is assumed. Compare profit per baseline
    room-night: a price cut of value_share vs a package that costs the hotel cost_share_of_value x value_share."""

def pricing_rules(slack, estimates, break_even, cfg) -> pd.DataFrame
    """One row per hotel x season with a rule and a reason:
    - capacity binds                              -> "Hold price: no spare rooms; never discount"
    - estimate not identified (elasticity >= 0)   -> "No evidence a discount fills rooms; use packages; test with an A/B test first"
    - CI lower bound beyond break-even             -> "A discount up to X% can pay; test it first"
    - otherwise                                    -> "Do not cut price; sell value-add packages instead"
    """
```

Notes:
- **Why the room-type panel is an upper bound:** the elasticity measures switching between room types within the same hotel and week. A hotel-wide discount needs guests to come *instead of not coming at all*, which is a weaker response. Put this argument in the summary.
- **Do not estimate a panel by the Part 2 guest segments.** Segment membership was defined partly by ADR, so a segment's price and size are linked by construction. A 1-sentence note in the summary explains why.
- Weekly occupancy for `capacity_slack` comes from the prepare stage's nightly occupancy table, aggregated to weeks. Capacity: 184 / 224.

## B4. The `pricing` stage (in `pipeline.py`, registered as `pricing`)

`run_pricing(figures=True, quick=False)` stays short, prints progress per Rule 16, and runs these 9 steps:

1. **Load and sample:** bookings plus the occupancy table; log the sample size.
2. **Naive elasticities:** hotel × week panel.
3. **Room-type panel:** overall, per hotel, and per hotel × season.
4. **Robustness:** tqdm over the grid.
5. **Price and cancellation.**
6. **Economics:** break-even grid (discount × cost share), capacity slack, discount scenarios (baseline year 2016 weekly data; elasticity values = the estimate, its CI bounds and `elasticity_scenarios`), package vs discount.
7. **Pricing rules** per hotel × season.
8. **Figures, tables, summary.**
9. Final line: `STAGE pricing COMPLETE …`.

### `--quick` pilot (under 60 seconds)

- Resort Hotel only; `min_cell_grid: [10]`; no market-segment panel
- Figures skipped; `_quick` outputs; no summary section

### Expected results (from a prototype; investigate, don't force, if yours differ a lot)

| Check | Expected |
| --- | --- |
| Sample (de-duplicated, no Non Refund, ADR > 0, nights ≥ 1) | ≈ 84,500 bookings |
| Naive hotel × week elasticity (pooled / month FE / week-of-year FE) | ≈ +0.89 / +1.17 / +1.95, positive: prices follow demand |
| Room-type panel, Resort (min cell 10) | negative, ≈ −0.5 to −0.65 (SE ≈ 0.16–0.20) |
| Room-type panel, City | positive (≈ +1.0): prices follow demand within room types too; not identified |
| Resort by season | all negative, ≈ −0.5 to −0.7 |
| Resort min-cell sensitivity (5 / 10 / 20) | ≈ −0.46 / −0.64 / −0.97: the estimate is fragile |
| Placebo, next week's price (Resort) | **not** ≈ 0 in the prototype (≈ −0.37, SE 0.14): leftover room-type trends. Report it as a failed placebo, meaning the estimate is not clean |
| Market-segment panel | ≈ +0.15, not identified |
| Price and cancellation | paying 10% above the going rate → ≈ +0.3 points cancellation (coefficient ≈ 0.032, SE ≈ 0.008) |
| Break-even elasticity, cost share 0.25 (10% / 20% / 30% discount) | ≈ −1.36 / −1.39 / −1.43 |
| Break-even, cost share 0.20 / 0.30 (10% discount) | ≈ −1.27 / −1.46 |

**How to read the result (put this in the summary in plain words):**
- The resort elasticity cannot be pinned down precisely: the robustness checks move it and a placebo fails.
- **The decision does not depend on the exact value.** Every resort estimate, even an upper bound on responsiveness, sits on the safe side of the break-even line (a discount needs elasticity beyond about −1.36). So room-rate discounts are very unlikely to raise profit.
- Value-add packages give the guest the same perceived value at about 40% of the cost.
- In weeks where capacity binds, a discount cannot sell extra rooms at all.

## B5. Figures (`outputs/figures/`, via `erfp.viz`)

| File | Content |
| --- | --- |
| `pr_01_price_follows_demand.png` | Weekly mean ADR vs weekly room-nights per hotel, colored by season, with the naive fit line: the positive slope |
| `pr_02_elasticity_estimates.png` | Coefficient plot with 95% CIs: naive models, room-type panel (overall, per hotel, per hotel × season), market-segment panel; shaded break-even band (−1.36 to −1.43) and a zero line |
| `pr_03_robustness.png` | Resort elasticity vs minimum cell size, plus the placebo coefficient with CI |
| `pr_04_break_even.png` | Break-even elasticity vs discount for each cost share, with the resort estimate's CI as a band |
| `pr_05_discount_scenarios.png` | Resort heatmap: profit change (%) by discount × elasticity scenario, one panel per season; cells at the capacity cap marked |
| `pr_06_capacity_slack.png` | Weekly occupancy distribution per hotel × season, with the 90% line |
| `pr_07_package_vs_discount.png` | Profit per baseline room-night: no action vs 10% discount vs 10%-value package, at the estimated elasticity and at −1.5 |
| `pr_08_price_cancel.png` | Binned relative price (vs going rate) against the residualised cancellation rate, with the fitted line |

## B6. Tables

`outputs/tables/`:
- `pr_sample.csv`
- `pr_naive_models.csv`
- `pr_panel_models.csv`
- `pr_robustness.csv`
- `pr_price_cancel.csv`
- `pr_break_even.csv`
- `pr_capacity_slack.csv`
- `pr_discount_scenarios.csv`
- `pr_package_vs_discount.csv`
- `pr_pricing_rules.csv`

## B7. Summary section (stage `pricing`)

Write it with `write_summary_section("pricing", ...)`. Sections:

1. Run info and timing per step
2. **Why naive elasticity is wrong** (table and one plain paragraph)
3. **Within-week room-type elasticity:** table; the upper-bound argument; why the City is not identified; why no Part 2 segment panel
4. **Robustness**, including the placebo result stated plainly
5. Price and cancellation (one sentence on what it means for rate parity and price matching)
6. **Economics:** break-even table, capacity slack, discount scenarios (resort), package vs discount
7. **Pricing rules** table, plus the plain reading from B4
8. Hand-off:
   - the pricing rules and package economics go to the marketing plan and the app
   - capacity slack goes to the channel plan
9. Figures (list every file)
10. Deviations and notes

## B8. Notebook and tests

**`notebooks/06_pricing.ipynb`** displays and explains only, in this order:
- naive, then within-week, then robustness, then price and cancellation, then economics, then rules

**Do not execute it** (Rule 15).

**`tests/test_pricing.py`**, synthetic or small samples; total under 30 seconds:
1. `pricing_sample` removes duplicates, Non Refund, ADR ≤ 0 and zero-night rows; a week's season equals its Monday's season.
2. `demand_panel` sums room-nights, averages ADR, and drops cells under `min_cell`.
3. Synthetic panel with true elasticity −0.8 plus week and room-type effects: `panel_elasticity` recovers −0.8 ± 0.1.
4. Synthetic data where price follows demand: the naive estimate is positive and the panel estimate is negative.
5. `break_even_elasticity(0.10, 0.25)` ≈ −1.36 (± 0.01); `break_even_elasticity(0.20, 0.25)` ≈ −1.39.
6. `discount_scenarios`: room-nights after never exceed capacity; with e = 0 and d > 0, revenue falls by exactly d.
7. `package_vs_discount`: with cost_share_of_value < 1, the package beats the discount at any elasticity.
8. `pricing_rules`: a binding-capacity row gets the "Hold price" rule; a positive elasticity gets the "not identified" rule.
9. `price_cancel_effect` on synthetic data with a known coefficient recovers it ± 0.01.
10. The `--quick` pilot writes only `_quick` files.

## B9. Commit plan (do not push)

1. `policy: wording, DoWhy explanation and seeded refuters` (B0)
2. `pricing: add config and dependency`
3. `pricing: add sample, demand panels and elasticity models`
4. `pricing: add robustness and price-cancel effect`
5. `pricing: add break-even, capacity slack, scenarios, packages and rules`
6. `pricing: add figures`
7. `pricing: add stage, tests, notebook and summary`

## B10. Hand-over

After the pilot is clean and committed, stop. Do not run full stages or execute notebooks. The B0 fixes change the policy outputs, so the full-run command reruns `policy` first. Print this command for the user, exactly:

```bash
set -o pipefail && mkdir -p outputs/logs && STAMP=$(date +%Y%m%d_%H%M) \
  && PYTHONUNBUFFERED=1 python -m erfp policy 2>&1 | tee "outputs/logs/policy_${STAMP}.log" \
  && PYTHONUNBUFFERED=1 python -m erfp pricing 2>&1 | tee "outputs/logs/pricing_${STAMP}.log" \
  && pytest \
  && jupyter nbconvert --to notebook --execute --inplace notebooks/05_policy_tests.ipynb notebooks/06_pricing.ipynb
```

Also give an estimate of the full-run time based on the pilot timings (policy took about 100 s last time).

## B11. Report (reply with this)

1. `pytest` result and run time.
2. B0 changes, in one line each.
3. Pilot result (labelled **pilot**, Resort only): every step's time; room-type panel elasticity with SE; by-season estimates; placebo coefficient; price-cancel effect; break-even values; the resort pricing rules.
4. Differences from expected values, with causes.
5. Commits.
6. The exact full-run command (B10) and the time estimate.

### Acceptance checklist (pilot stage)

- [ ] B0 fixes committed
- [ ] `pytest` passes (all stages, under 2 minutes)
- [ ] `python -m erfp pricing --quick` runs end to end in under 60 s with step headers, and writes only `_quick` files
- [ ] No full run executed; notebooks not executed
- [ ] Full-run command and time estimate handed over
