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
│   └── pipeline.py
├── notebooks/
│   ├── 01_data_kpis_eda.ipynb
│   ├── 02_segments_and_packages.ipynb
│   ├── 03_cancellation_model.ipynb
│   ├── 04_demand_forecast.ipynb
│   └── 05_policy_tests.ipynb
├── tests/
│   ├── test_prepare.py
│   ├── test_segment.py
│   ├── test_model.py
│   ├── test_forecast.py
│   └── test_policy.py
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
│   ├── figures/         eda_01…eda_13, sheets_*, seg_01…seg_06, rules_01…rules_03, model_01…model_12, fc_01…fc_08, pol_01…pol_09 (.png)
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





# Part B — Current task: policy tests (stage `policy`)

Follow Rule 15: build, test, run the **pilot only**, commit, then hand over the full-run command. When finished, reply with the report in B12.

## B1. Goal

Before a resort changes a policy, it should know two things: **does the policy actually work, and how would we prove it?** This stage answers both with the Week 8–9 techniques (A/B testing and causal inference).

1. **Causal channel study (observational).** Do bookings made **directly** cancel less than bookings made through an **online travel agent**, once we account for *who* books direct? This is a lever a hotel controls through direct-booking perks. Methods:
   - propensity scores, nearest-neighbour matching, inverse-probability weighting and doubly robust (AIPW) estimation
   - covariate balance checks
   - DoWhy refutation tests
   - an E-value sensitivity analysis
   - Convert the effect into money: the largest perk a hotel can afford to move one booking from an agent to direct.
2. **What the data cannot tell us about deposits.** Once the "Non Refund" artifact is removed, only 162 "Refundable" bookings remain, 130 of them group bookings at the resort. Show this honestly:
   - run the same matching on Refundable vs No Deposit, with a wide CI, labelled not decision-grade
   - show that matching cannot repair the Non Refund recording artifact
   - conclude that **the deposit question needs a field experiment**, then design it.
3. **A/B test plan** for three policies a Cox's Bazar resort could trial: reconfirmation messages, advance requests and a direct-booking perk. For each:
   - unit, population, primary and guardrail metrics
   - baseline taken from our data
   - minimum detectable effect and sample size per arm
   - duration in weeks for our resort (184 rooms) and for a typical 100-room resort
   - money per week if the effect is real
4. **Simulation evidence for the design:**
   - power curves confirmed by simulation
   - how much the **cancellation risk score makes experiments cheaper** when used as a covariate (regression adjustment)
   - why **peeking** at results every day inflates false positives

## B2. Setup

1. Append to `requirements.txt`, then install:

   ```
   # ---- policy tests ----
   dowhy>=0.12
   ```

   `statsmodels` is already installed. If `dowhy` cannot be imported, the stage still runs: skip the refuters, log a warning and record it in "Deviations and notes".

2. Append this block to `config.yaml` exactly. Quote any string YAML could read as a boolean.

   ```yaml
   causal:
     sample:                          # applied to every causal analysis
       exclude_duplicates: true       # duplicated rows would shrink CIs artificially
     channel_study:
       deposit_types: ["No Deposit"]  # keep the Non Refund artifact out
       treatment: {column: market_segment, value: "Direct"}
       control:   {column: market_segment, value: "Online TA"}
       outcome: is_canceled
       covariates_numeric: [lead_time, total_nights, weekend_share, adr, adults, children, babies,
                            is_repeated_guest, previous_cancellations, previous_bookings_not_canceled]
       log_transform: [lead_time, total_nights, adr]
       covariates_categorical: [hotel, arrival_month, arrival_date_year, meal, reserved_room_type, customer_type]
       # Left out on purpose: they can be caused by the channel (mediators) or recorded after booking.
       excluded_on_purpose: [total_of_special_requests, required_car_parking_spaces, booking_changes,
                             days_in_waiting_list, assigned_room_type, agent, company, country,
                             distribution_channel, deposit_type]
       propensity_model: {C: 1.0, max_iter: 3000}
       caliper_sd: 0.2                # caliper on the logit of the propensity score, in SDs
       trim: [0.01, 0.99]             # propensity clipping for weighting estimators
       smd_threshold: 0.1             # balance target after matching
       bootstrap: 500
       by_hotel: true
       dowhy:
         estimator: backdoor.propensity_score_weighting
         refuters: [placebo_treatment_refuter, random_common_cause, data_subset_refuter]
         simulations: 20
         subset_fraction: 0.8
     deposit_check:
       comparisons:
         - {name: refundable_vs_none, treatment: "Refundable", control: "No Deposit"}
         - {name: nonrefund_vs_none,  treatment: "Non Refund", control: "No Deposit"}
       min_treated_for_decision: 1000   # below this an estimate is reported as "not decision-grade"
     value:
       resale_share: 0.30             # ASSUMED share of a cancelled booking's value recovered by resale
       hotel: "Resort Hotel"          # money view for our resort

   experiments:
     alpha: 0.05
     power: 0.80
     hotel: "Resort Hotel"
     baseline_period: test            # baselines and volumes from the most recent (test) period
     typical_resort_rooms: 100        # durations also shown for a typical 100-room resort (volume x 100/184)
     simulations: 1000
     adjustment_covariate: p_seasonal # risk score used for regression adjustment (from the forecast stage)
     peeking: {looks: [1, 5, 10, 30], n_per_arm: 1500, simulations: 1000}
     tests:
       reconfirmation:
         unit: booking
         population: {risk_band: [medium, high]}
         primary: is_canceled
         guardrail: "complaints or opt-outs per 1,000 messages (track, no power target)"
         relative_effects: [0.05, 0.10, 0.15]
         design_effect: 0.10          # effect used for the main design and the simulated experiment
       advance_request:
         unit: booking
         population: {risk_band: [high]}
         primary: is_canceled
         guardrail: "booking completion rate (non-inferiority margin 3 points, ASSUMED baseline 0.95)"
         guardrail_baseline: 0.95
         guardrail_margin: 0.03
         relative_effects: [0.10, 0.20, 0.30]
         design_effect: 0.20
       direct_perk:
         unit: website visitor
         population: all
         primary: direct booking conversion
         guardrail: "average booking value (must not fall)"
         baseline_conversion: 0.02      # ASSUMED (not in the data)
         visitors_per_week: 2000        # ASSUMED for a 184-room resort; scaled for 100 rooms
         relative_effects: [0.10, 0.20, 0.30]
         design_effect: 0.20
   ```

## B3. `src/erfp/causal.py` — required public API

```python
def causal_sample(df, study_cfg: dict) -> pd.DataFrame
    """Return the analysis sample: de-duplicated, deposit filter, treatment vs control rows only, with T (0/1) and y."""

def covariate_matrix(sample, study_cfg) -> pd.DataFrame
    """Return the design matrix: log-transformed numerics plus one-hot categoricals (drop_first)."""

def propensity_scores(X, T, cfg) -> np.ndarray
    """Return P(T=1 | X) from a standardised logistic regression."""

def match_nearest(ps, T, caliper_sd: float) -> pd.DataFrame
    """1:1 nearest-neighbour matching on logit(ps) with replacement, within the caliper.
    Return treated index, control index and distance; report unmatched treated units."""

def balance_table(X, T, matched: pd.DataFrame) -> pd.DataFrame
    """Return the standardised mean difference per covariate before and after matching."""

def att_matched(y, matched, n_boot: int, seed: int) -> dict
    """Return ATT (treated minus matched control rate), bootstrap 95% CI over matched pairs, treated and control rates."""

def att_ipw(y, T, ps, trim) -> dict
    """Return the ATT with odds weights ps/(1-ps) for controls, plus a bootstrap CI."""

def ate_aipw(X, y, T, ps, trim) -> dict
    """Return the doubly robust ATE (outcome models: logistic regression per arm) plus a bootstrap CI."""

def e_value(rr: float) -> float
    """Return the E-value for a risk ratio (invert it first if rr < 1)."""

def dowhy_refute(sample, X, cfg) -> pd.DataFrame
    """Build a DoWhy CausalModel (common causes = covariates), estimate with cfg estimator, run the refuters.
    Return estimate, refuter name, new effect and p-value where provided."""

def channel_value(rates: dict, booking_value: float, commission: float, resale_share: float) -> dict
    """Return expected net revenue per booking for control and treated, and the difference
    (= the most a perk can cost per booking moved from the agent to direct)."""
```

Notes:
- Expected net revenue per booking = `(1 − cancel) × V × (1 − commission) + cancel × resale_share × V × (1 − commission)`.
  - Use the matched control rate for the agent booking.
  - Use `kpi.commission` for the commissions (Online TA 0.18, Direct 0.00).
  - `V` = mean `revenue` of the treated resort bookings.
  - Report the result in EUR and as a share of `V`.
- **ATT vs ATE:** matching and IPW estimate the effect *for the kind of guests who book direct* (ATT). AIPW estimates it for everyone (ATE). They differ because the groups differ; explain this in one plain sentence.
- **Deposit checks** use the same functions with `deposit_check.comparisons`, restricted to the same covariates. Label any comparison with fewer than `min_treated_for_decision` treated bookings as "not decision-grade". For Non Refund, say plainly that matching on observed covariates cannot remove a recording artifact.

## B4. `src/erfp/experiment.py` — required public API

```python
def population_stats(df, predictions, seasonal, test_cfg, exp_cfg) -> dict
    """Return weekly volume, baseline rate, mean booking value and adjustment covariate for the test population
    (resort, baseline period). Weekly volume = population bookings / weeks in the baseline period."""

def sample_size_two_proportions(p1, rel_effect, alpha, power) -> int
    """Return n per arm for a two-sided two-proportion test (statsmodels NormalIndPower, Cohen's h)."""

def sample_size_noninferiority(p, margin, alpha, power) -> int
    """Return n per arm for a one-sided non-inferiority test on a proportion (guardrails)."""

def duration_weeks(n_per_arm, weekly_volume) -> float
    """Return weeks needed to enrol 2 x n_per_arm units."""

def test_plan(...) -> pd.DataFrame
    """One row per test x relative effect: unit, population, primary, guardrail, baseline, target rate,
    n per arm, weeks (184 rooms), weeks (100 rooms), money per week if the effect is real."""

def simulate_power(pool_p, n_per_arm, rel_effect, adjust: bool, sims, seed) -> float
    """Simulate trials: draw units from pool_p, apply the effect to the treated arm, test with a
    difference in proportions (adjust=False) or OLS with the risk score as a covariate (adjust=True)."""

def simulate_peeking(pool_p, n_per_arm, looks, sims, seed) -> pd.DataFrame
    """A/A trials checked at equally spaced looks; return the share declaring significance at any look."""

def analyse_experiment(y, T, covariate=None) -> dict
    """Return the effect estimate, 95% CI and p-value: difference in proportions, and regression-adjusted
    if a covariate is given."""
```

Notes:
- **Calibrate the simulation pool to reality.** Draw `pool_p` from the population's `p_seasonal` values (forecast stage). Then shift them on the logit scale so their mean equals the population's actual baseline rate (reuse `forecast.recalibrate`). Raw `p_cal` averages about 0.57 in this population, against an actual 0.69, so an unshifted pool would understate power.
- Money per week if the effect is real = weekly volume × baseline × relative effect × `(1 − resale_share)` × mean booking value, in EUR.
  - For `direct_perk`: extra direct bookings per week × the channel value difference from B3.
  - This is a planning figure, not a promise.

## B5. The `policy` stage (in `pipeline.py`, registered as `policy`)

`run_policy(figures=True, quick=False)` stays short, prints progress per Rule 16, and runs these 10 steps:

1. **Load:** clean bookings, `predictions.parquet` and `predictions_seasonal.parquet`. If an input is missing, raise an error naming the stage to run first.
2. **Channel sample and propensity:** sample size, raw rates, propensity overlap (share of treated with ps > 0.99 or < 0.01).
3. **Matching and balance:** matched count, SMD table, max |SMD| before and after.
4. **Effects:** matched ATT, IPW ATT and AIPW ATE, each with a bootstrap CI (tqdm), overall and by hotel. Add the E-value from the matched risk ratio.
5. **DoWhy:** estimate plus refuters (tqdm over refuters).
6. **Money view:** channel value per booking moved to direct (resort).
7. **Deposit checks:** both comparisons, flagged.
8. **Test plan:** all three tests × relative effects; the guardrail sample size for `advance_request`.
9. **Simulations:**
   - power curves for the reconfirmation test, plain vs adjusted, at n = {0.6, 0.7, 0.8, 0.9, 1.0, 1.2} × the analytic n
   - the peeking A/A study
   - one simulated reconfirmation experiment at the designed n with the true effect = `design_effect`, analysed both ways
10. **Figures, tables, summary,** then the final `STAGE policy COMPLETE …` line.

### `--quick` pilot (must finish in under 60 seconds)

- 10,000-row random sample for the channel study
- 50 bootstrap draws; 3 refuter simulations; 100 power and peeking simulations
- Figures skipped; outputs written with a `_quick` suffix; no summary section

### Expected results (from a prototype; investigate, don't force, if yours differ a lot)

| Check | Expected |
| --- | --- |
| Channel sample (de-duplicated, No Deposit, Direct or Online TA) | 63,285 bookings, 11,764 direct |
| Raw cancel rates | direct 14.7% vs online agent 35.4% (−20.7 points) |
| Propensity medians | treated ≈ 0.28, control ≈ 0.12; good overlap |
| Matching (caliper 0.2 SD) | ≈ 11,748 of 11,764 treated matched |
| Max \|SMD\| | 0.67 before (lead time) → ≈ 0.03 after |
| Matched ATT | ≈ −8.7 points (95% CI ≈ −9.7 to −7.8) |
| IPW ATT | ≈ −7.8 points |
| AIPW ATE | ≈ −14.5 points (different population: everyone, not direct bookers) |
| ATT by hotel | Resort ≈ −7.2, City ≈ −10.4 points |
| E-value | ≈ 2.5 (risk ratio ≈ 0.63) |
| Refundable vs No Deposit | 162 treated before de-duplication (fewer after), mostly groups; very wide CI; not decision-grade |
| Resort volume (baseline period) | ≈ 354 bookings per week overall; medium+high bands ≈ 34% → ≈ 122 per week |
| Reconfirmation baseline (medium+high) | ≈ 0.692 |
| Reconfirmation n per arm for 5% / 10% / 15% relative | ≈ 2,881 / 738 / 334 → ≈ 47 / 12 / 5 weeks at 184 rooms |
| Risk-score adjustment | power ≈ 0.78 → ≈ 0.84 at n = 738, i.e. about 10% fewer bookings for 80% power |
| Peeking (A/A) | 1 look ≈ 4–5%, 10 looks ≈ 20%, 30 looks ≈ 31% false positives |

## B6. Figures (`outputs/figures/`, via `erfp.viz`)

| File | Content |
| --- | --- |
| `pol_01_channel_effects.png` | Raw difference, matched ATT, IPW ATT and AIPW ATE with 95% CIs (points with error bars), overall and per hotel; zero line |
| `pol_02_balance.png` | Love plot: \|SMD\| per covariate before vs after matching, with the 0.1 line; readable names, top 20 |
| `pol_03_propensity_overlap.png` | Propensity distributions, direct vs online agent (before and after matching) |
| `pol_04_refutation.png` | DoWhy estimate vs each refuter's new effect (the placebo should be about 0) |
| `pol_05_power_curves.png` | Reconfirmation: analytic power vs n per arm for each relative effect, with simulated points plain vs adjusted |
| `pol_06_test_durations.png` | Weeks needed per test and relative effect, 184-room vs 100-room resort (grouped bars, log scale if needed) |
| `pol_07_peeking.png` | False-positive rate vs number of looks, with the 5% line |
| `pol_08_simulated_experiment.png` | The simulated reconfirmation trial: control vs treatment rates, effect with CI, plain vs adjusted |
| `pol_09_deposit_evidence.png` | Refundable and Non Refund vs No Deposit: raw vs matched estimates with CIs, labelled "not decision-grade" / "recording artifact" |

## B7. Tables

`outputs/tables/`:
- `pol_channel_sample.csv`
- `pol_balance.csv`
- `pol_channel_effects.csv` (method × scope: estimate, CI, n)
- `pol_sensitivity.csv` (risk ratio, E-value)
- `pol_refutation.csv`
- `pol_channel_value.csv`
- `pol_deposit_check.csv`
- `pol_test_plan.csv`
- `pol_power_sim.csv`
- `pol_peeking.csv`
- `pol_simulated_experiment.csv`

## B8. Summary section (stage `policy`)

Write it with `write_summary_section("policy", ...)`. Sections:

1. Run info and timing per step
2. **Channel study:** question, sample, covariates and why the excluded ones are excluded
3. Balance and overlap
4. **Effects:** table; plain reading ("about X of the Y-point raw gap is explained by who books direct; the remaining Z points is the estimated channel effect"); ATT vs ATE sentence; by hotel
5. Robustness: refuters and E-value in plain words ("an unmeasured factor would need to be associated with both channel and cancellation by a risk ratio of about 2.5 to explain the effect away")
6. **Money view:** most a perk can cost per booking moved to direct, with the stated assumptions
7. **Deposits: what the data cannot tell us,** and why this leads to an experiment
8. **Test plan:** table, durations at 184 and 100 rooms, money per week; which tests are realistic for a single resort
9. Simulation evidence: power check, the risk-score adjustment saving, peeking
10. Hand-off:
    - the channel effect and value go to the channel plan and the marketing plan
    - the test plan goes to the report and the app's "experiments" page
11. Figures (list every file)
12. Deviations and notes

## B9. Notebook and tests

**`notebooks/05_policy_tests.ipynb`** displays and explains only, in this order:
- the channel question, then balance, then effects, then robustness, then money, then deposits, then the test plan, then simulations

**Do not execute it** (Rule 15).

**`tests/test_policy.py`**, on synthetic data or small samples; total under 30 seconds:
1. `causal_sample` keeps only treatment and control rows, removes duplicates and applies the deposit filter.
2. No `excluded_on_purpose` column, and nothing from `columns.leakage`, enters `covariate_matrix`.
3. Synthetic data with a known effect of −0.10 and confounding by one covariate: the raw difference is biased, and the matched ATT recovers −0.10 ± 0.03.
4. `match_nearest` respects the caliper and returns only valid indices.
5. `balance_table`: SMD after ≤ SMD before for the confounder in test 3.
6. `e_value(0.63)` ≈ 2.55 (± 0.02); `e_value(1)` = 1.
7. `channel_value` matches a hand calculation.
8. `sample_size_two_proportions(0.692, 0.10, 0.05, 0.8)` ≈ 738 (± 5).
9. `duration_weeks(738, 122)` ≈ 12.1.
10. `simulate_power` with no effect gives a rejection rate ≈ alpha (±0.03 with 1,000 sims).
11. `simulate_peeking`: false positives with 10 looks > with 1 look.
12. The pool shift: after recalibration the mean of `pool_p` equals the baseline (±1e-6).
13. `analyse_experiment` with a covariate returns a CI no wider than without it, on data where the covariate predicts y.
14. The `--quick` pilot writes only `_quick` files.

## B10. Commit plan (do not push)

1. `policy: add config and dependency`
2. `policy: add causal sample, propensity, matching and balance`
3. `policy: add effect estimators, E-value, refutation and channel value`
4. `policy: add deposit checks`
5. `policy: add test plan, power, simulation and peeking`
6. `policy: add figures`
7. `policy: add stage, tests, notebook and summary`

Do not update "Completed stages"; that happens after the full run has been checked.

## B11. Hand-over

After the pilot is clean and committed, stop. Do not run the full stage or execute the notebook. Print this command for the user, exactly:

```bash
set -o pipefail && mkdir -p outputs/logs && PYTHONUNBUFFERED=1 python -m erfp policy 2>&1 | tee "outputs/logs/policy_$(date +%Y%m%d_%H%M).log" \
  && pytest \
  && jupyter nbconvert --to notebook --execute --inplace notebooks/05_policy_tests.ipynb
```

Also give an estimate of the full-run time based on the pilot timings.

## B12. Report (reply with this)

1. `pytest` result and run time.
2. Pilot result (labelled **pilot**, 10k sample): every step's time; raw difference; matched ATT; max |SMD| after; E-value; reconfirmation n per arm at 10%; peeking false positives.
3. Differences from expected values, with causes.
4. Commits.
5. The exact full-run command (B11) and the time estimate.

### Acceptance checklist (pilot stage)

- [ ] `pytest` passes (all stages, under 2 minutes)
- [ ] `python -m erfp policy --quick` runs end to end in under 60 s with step headers and tqdm bars, and writes only `_quick` files
- [ ] No full run executed; notebook not executed
- [ ] Full-run command and time estimate handed over
