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
│   └── pipeline.py
├── notebooks/
│   ├── 01_data_kpis_eda.ipynb
│   ├── 02_segments_and_packages.ipynb
│   └── 03_cancellation_model.ipynb
├── tests/
│   ├── test_prepare.py
│   ├── test_segment.py
│   └── test_model.py
├── data/
│   ├── raw/             hotel_bookings.csv (ignored), MANIFEST.json, .gitkeep
│   └── processed/       bookings_clean.parquet, occupancy_nightly.parquet, segments.parquet, predictions.parquet (ignored), .gitkeep
├── outputs/
│   ├── tables/          prepare: audit_raw, cleaning_log, cancel_rates, outliers, feature_sets, split_sizes
│   │                    segment: seg_k_selection, segment_profiles, segment_stability, segment_vs_market,
│   │                             rfm_summary, rules_sweep, rules_general, rules_upsell, rules_by_group, packages,
│   │                             segment_by_hotel, package_segments
│   │                    model:   model_* tables (see the model stage)
│   ├── figures/         eda_01…eda_13, sheets_*, seg_01…seg_06, rules_01…rules_03, model_01…model_12 (.png)
│   ├── sheets/          kpi_monthly.csv, occupancy_monthly.csv, channel_assumptions.csv,
│   │                    capacity.csv, kpi_check.csv
│   ├── templates/       booking_log_template.csv (for hotels without booking software)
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
pytest
jupyter nbconvert --to notebook --execute --inplace notebooks/<notebook>.ipynb
```

## Completed stages

- `prepare` (data preparation, KPIs, EDA): done and verified — 119,208 clean rows; capacity 184 / 224; Google Sheets KPI check all OK. Do not change its outputs unless Part B asks.
- `segment` (guest segmentation and package rules): done — k = 5 (mean seed ARI 0.998); five behaviour-based segments (early-planning long stays, weekday short stays, weekend breaks, last-minute direct & corporate, family holidays); 3 packages (one per upsell item: half board, parking, high requests); Apriori = FP-Growth; `segments.parquet` 119,208 rows; Resort-only profiles and revenue shares (sum to 1). Season bug fixed (YAML `off` quoted; config rejects boolean keys). Do not change its outputs unless Part B asks.
- `model` (cancellation model): done — honest test AUC rate-table 0.68 / logreg 0.835 / random forest 0.837 / LightGBM 0.843; leakage audit shows random-split +0.05 (duplicate leak, gone after dedup) and target-leak 1.00; final model = random forest (highest validation policy value) but on **test the highest-AUC model is not the most profitable** — logreg earns the most (€1.05M vs act-on-everyone €0.63M, perfect foresight €1.79M); lite model AUC 0.71 (0.77 with the advance-paid artifact), keeps 84% of the value; `predictions.parquet` 119,208 rows. 75 tests pass. Do not change its outputs unless Part B asks.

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

---



# Part B — Current task: cancellation model (stage `model`)

When finished, reply with the report in B12.

## B1. Goal

Answer three business questions with the Week 5–6 techniques (classification, evaluation, imbalance, calibration, explainability):

1. **Which bookings will cancel, and why?** Predict `is_canceled` at booking time, explain each prediction in plain words (top 3 reasons), and put every booking in a risk band with an action.
2. **How good would the model look if we evaluated it the wrong way?** A leakage audit shows how evaluation choices inflate scores, and why our honest setup is the one to trust.
3. **Which model makes the hotel the most money?** Compare models by the money value of the decisions they drive, not only by AUC. This is the project's research hook: *the most accurate model is not necessarily the most profitable one.*

A fourth, practical output: a **"lite" model** that uses only the fields a small hotel can record in a simple booking log, with a CSV template, so a resort without booking software can still use the tool.

Everything runs with `python -m erfp model`. It reads `data/processed/bookings_clean.parquet` (prepare) and `data/processed/segments.parquet` (segment). If either is missing, raise a clear error telling the user which stage to run first.

## B2. Setup

1. Append to `requirements.txt`, then install:

   ```
   # ---- cancellation model ----
   lightgbm>=4.3
   shap>=0.45
   imbalanced-learn>=0.12
   ```

2. Append this block to `config.yaml` exactly. These values are decisions already made, and the code reads them from here. Quote every string that YAML could read as a boolean (`"off"`, `"yes"`, `"no"`, `"on"`).

   ```yaml
   model:
     feature_set: core              # honest set: no leakage, no late features, no country
     add_segment_feature: true      # add segment_id from segments.parquet as a categorical
     fit_on: train                  # models fit on train only
     calibrate_on: valid            # calibration and threshold choice use valid only
     evaluate_on: test              # test is touched once, for final numbers
     candidates: [rate_table, logreg, random_forest, lightgbm]
     rate_table_keys: [hotel, deposit_type, lead_bucket]   # baseline: train cancel rate per cell
     tuning:                        # small grids, chosen by validation ROC AUC
       logreg: {C: [0.01, 0.1, 1.0, 10.0]}
       random_forest: {n_estimators: [300], min_samples_leaf: [2, 5, 10], max_features: ["sqrt", 0.3]}
       lightgbm: {num_leaves: [15, 31, 63], min_child_samples: [20, 50, 100],
                  learning_rate: 0.05, n_estimators_max: 2000, early_stopping_rounds: 50}
     quick_tuning:                  # used with --quick (smoke runs and tests)
       logreg: {C: [1.0]}
       random_forest: {n_estimators: [100], min_samples_leaf: [5], max_features: ["sqrt"]}
       lightgbm: {num_leaves: [31], min_child_samples: [50],
                  learning_rate: 0.1, n_estimators_max: 300, early_stopping_rounds: 20}
     imbalance_methods: [none, class_weight, smote]   # compared on logreg and lightgbm
     calibration_methods: [sigmoid, isotonic]
     calibration_bins: 10           # equal-frequency bins for reliability curves and ECE
     shap_sample: 5000              # test rows used for SHAP plots
     n_reasons: 3                   # reasons shown per booking
     bootstrap_samples: 500
     leakage_audit:                 # every scenario uses the same LightGBM settings (best tuned)
       scenarios: [honest, late_features, with_country, full, random_split,
                   random_split_dedup, target_leak]
       random_split_test_share: 0.25
       target_leak_column: reservation_status

   decision:
     # ASSUMED economics of acting early on a booking flagged as risky
     # (ask for an advance, or send a reconfirmation / free date-change offer).
     # Varied in the sensitivity analysis. Values are shares of the booking's value.
     value_column: revenue          # adr x total_nights (EUR)
     recovery: 0.30                 # saved when we act on a booking that would have cancelled
     friction: 0.15                 # lost when we act on a booking that would have stayed
     strict_friction: 0.30          # tougher action (advance request) -> higher threshold
     sensitivity:
       recovery: [0.20, 0.30, 0.50]
       friction: [0.05, 0.10, 0.15, 0.20, 0.30]
     threshold_grid: {start: 0.05, stop: 0.95, step: 0.01}

   risk_bands:                      # thresholds come from decision.py (chosen on valid)
     low:    {action: "Standard confirmation"}
     medium: {action: "Reconfirmation message 7 days before arrival"}
     high:   {action: "Ask for an advance or offer a free date change"}

   lite:
     # Fields a small hotel can keep in a one-sheet booking log.
     template_columns: [booking_id, booking_date, arrival_date, nights, adults, children,
                        channel, room_rate, advance_paid, status]
     channel_map:                   # dataset market_segment -> template channel
       Online TA: online_agent
       Offline TA/TO: offline_agent
       Groups: group
       Direct: direct
       Corporate: corporate
     channel_other: other
     # advance_paid is recorded in the template but NOT used as a model feature:
     # in this dataset "Non Refund" is a recording artifact (see Data facts), so the
     # model would learn that paying an advance raises cancellations. The deposit
     # effect is studied causally in a later stage instead.
     exclude_features: [advance_paid]
     property_type_default: resort  # the app's default for a Cox's Bazar resort

   reason_labels:                   # original column -> plain label for reason text
     lead_time: "Booked {value:.0f} days ahead"
     deposit_type: "Deposit type: {value}"
     market_segment: "Booked via: {value}"
     distribution_channel: "Channel: {value}"
     customer_type: "Customer type: {value}"
     total_of_special_requests: "Special requests: {value:.0f}"
     required_car_parking_spaces: "Parking requested: {value:.0f}"
     previous_cancellations: "Previous cancellations: {value:.0f}"
     prior_cancel_rate: "Past cancel rate: {value:.0%}"
     adr: "Nightly rate: EUR {value:.0f}"
     total_nights: "Nights: {value:.0f}"
     agent: "Agent: {value}"
     segment_id: "Guest segment: {value}"
     _default: "{column}: {value}"
   ```

3. Add `outputs/templates/` with a `.gitkeep`. Model files in `outputs/models/` stay git-ignored.

## B3. Lite model and booking-log template

`features.py` gets one new public function, `lite_frame(df, from_template=False) -> pd.DataFrame`. It builds the lite feature matrix either from the clean dataset or from a filled booking-log template:

| Lite feature | From the dataset | From the template |
| --- | --- | --- |
| `lead_time` | `lead_time` | `arrival_date − booking_date` in days |
| `nights` | `total_nights` | `nights` |
| `weekend_share` | `weekend_share` | weekend nights (Fri and Sat nights) ÷ nights, computed from `arrival_date` and `nights`, vectorised |
| `adults`, `children` | `adults`, `children + babies` | `adults`, `children` |
| `room_rate` | `adr` | `room_rate` |
| `month_sin`, `month_cos` | from arrival month | from `arrival_date` |
| `resort` | `hotel == "Resort Hotel"` | `lite.property_type_default == "resort"` |
| `channel_*` one-hot | `market_segment` mapped by `lite.channel_map` | `channel` |

- Check that the dataset's `weekend_share` definition and your template computation agree on a sample of 1,000 rows (a test asserts ≥ 99% exact agreement; document any definition difference).
- Write `outputs/templates/booking_log_template.csv`: the header from `lite.template_columns` plus 3 realistic example rows (Cox's Bazar style: a family on a 3-night Eid stay via an online agent, a direct weekend couple, a corporate one-nighter). `status` holds `stayed` / `cancelled` / blank for future bookings.
- Train the lite model with the same tuning code (LightGBM and logistic regression; keep the better on validation decision value), calibrate on valid, and save it as `outputs/models/cancel_model_lite.joblib`.
- Ablation: also report the lite LightGBM **with** `advance_paid` added, to show what the artifact would have done to the score. It is not saved or used.

## B4. `src/erfp/model.py` — required public API

Keep functions small. All randomness uses `project.seed`.

```python
def load_model_data(quick: bool = False) -> pd.DataFrame
    """Return clean bookings merged with segment_id (category; -1 for complimentary), with split labels."""

def split_masks(df) -> dict[str, np.ndarray]
    """Return train/valid/test boolean arrays (wraps features.time_split)."""

def make_estimator(name: str, params: dict, imbalance: str = "none") -> Pipeline
    """Return an unfitted pipeline: preprocessor (core or core+segment) + estimator.
    imbalance: none | class_weight | smote (imblearn Pipeline, SMOTE after preprocessing, train only)."""

def rate_table_predict(train_df, other_df) -> np.ndarray
    """Baseline: train cancellation rate per model.rate_table_keys cell; unseen cells get the overall train rate."""

def tune(name: str, df, masks, grid: dict) -> tuple[Pipeline, pd.DataFrame]
    """Fit every grid point on train, score ROC AUC on valid; return the best fitted pipeline and the tuning table.
    LightGBM uses early stopping on valid; record best_iteration."""

def calibrate(fitted, df_valid, y_valid, method: str)
    """Return a calibrated model (CalibratedClassifierCV with FrozenEstimator) fitted on valid only."""

def evaluate(y, p, value, thresholds: dict) -> dict
    """Return roc_auc, pr_auc, brier, log_loss, ece, and precision/recall/F1 at each given threshold."""

def reliability_table(y, p, bins: int) -> pd.DataFrame
    """Return mean predicted vs observed rate per equal-frequency bin."""

def leakage_audit(df, masks, lgb_params: dict) -> pd.DataFrame
    """Run every model.leakage_audit scenario with identical LightGBM settings; return test AUC, PR AUC, Brier,
    n_train, n_test and inflation vs honest."""

def explain(model, X_sample: pd.DataFrame, raw_sample: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]
    """Return (global importance per ORIGINAL column, per-row SHAP values per original column).
    TreeExplainer for tree models, LinearExplainer for logistic regression; explain the uncalibrated
    model inside a calibrated wrapper (calibration is monotonic, so the order of reasons is unchanged)."""

def reason_text(shap_row: pd.Series, raw_row: pd.Series, n: int) -> list[str]
    """Return the n strongest risk-RAISING reasons as plain text using config reason_labels."""

def save_model(model, meta: dict, path: Path) -> None
    """Save the model with joblib and its metadata as JSON (features, thresholds, costs, metrics, git hash, date)."""
```

Notes:

- **Map one-hot columns back to original columns** before summing SHAP values. Transformer output names look like `cat__deposit_type_Non Refund` or `hc_agent__agent_9`; match each to the longest original column name it contains. A test covers this.
- `ece` = expected calibration error over `model.calibration_bins` equal-frequency bins.
- The preprocessor comes from `features.build_preprocessor`. Add `segment_id` to the categorical list only when `model.add_segment_feature` is true; do not edit `features.categorical` in config.
- Segment labels were fitted on train-period data only, so using them as a feature does not leak.

## B5. `src/erfp/decision.py` — required public API

This module turns probabilities into money. Later stages (channel plan, app) reuse it, so keep it independent of model code.

```python
def policy_value(p, y, value, threshold, recovery, friction) -> float
    """Money value of acting on every booking with p >= threshold:
    sum over flagged of  y*recovery*value - (1-y)*friction*value.  Doing nothing = 0."""

def best_threshold(p, y, value, recovery, friction, grid) -> tuple[float, float]
    """Return (threshold, value) maximising policy_value on the given (validation) data."""

def reference_values(y, value, recovery, friction) -> dict
    """Return value of 'act on everyone', 'act on no one' (0) and 'perfect foresight' (sum of y*recovery*value)."""

def sensitivity_table(preds: dict[str, dict], y_valid, y_test, value_valid, value_test, grid) -> pd.DataFrame
    """For every (recovery, friction) pair and model: choose the threshold on valid, report test value,
    share of perfect-foresight value captured, and the rank of each model."""

def bootstrap_values(preds_test: dict, y, value, thresholds: dict, n: int, seed: int) -> pd.DataFrame
    """Resample test bookings n times with thresholds fixed; return mean and 95% CI of value and AUC per model,
    plus the value and AUC difference (and CI) between the final model and the highest-AUC model."""

def risk_bands(p, t_medium, t_high) -> pd.Series
    """Return low / medium / high labels (categorical, ordered)."""
```

- `t_medium` = best threshold on valid at (`recovery`, `friction`).
- `t_high` = best threshold on valid at (`recovery`, `strict_friction`).
- If `t_high < t_medium`, set `t_high = t_medium` and log a warning.

## B6. The `model` stage (in `pipeline.py`, registered as `model`)

`run_model(figures=True, quick=False)` must stay short. It calls the functions above in this order and times each step with the existing `timed` helper. Log row counts at every step.

1. **Load:** data plus segments. Log split sizes and cancellation rates per split (expected 0.362 / 0.335 / 0.412).
2. **Baseline:** rate table predictions for valid and test.
3. **Tune:** logistic regression, random forest and LightGBM with `model.tuning` (or `quick_tuning` with `--quick`). Save the tuning table.
4. **Segment feature check:** refit the best LightGBM with and without `segment_id`. Report the validation AUC difference; it is expected to be small, and this documents the integration either way.
5. **Imbalance comparison:** logistic regression and LightGBM with `none`, `class_weight` and `smote`. Report test AUC, Brier and mean predicted probability. The expectation is that AUC barely moves while calibration gets worse, which is why we calibrate instead of resampling. Keep `none` for the final models unless validation value clearly favours another method.
6. **Calibrate:** for each tuned model, fit sigmoid and isotonic on valid. Keep the method with the lower validation Brier score per model.
7. **Decisions:**
   - On valid, choose `t_medium` and `t_high` per model.
   - Compute test value for every model plus the reference values (act on everyone, perfect foresight).
   - Build the full sensitivity table.
   - **Final model** = highest *validation* policy value at the default costs. It need not be the highest-AUC model; say which one won and why.
8. **Test evaluation, once:** metrics table for all models and baselines, reliability tables and the bootstrap.
9. **Leakage audit:** all scenarios with the final LightGBM settings.
10. **Explain:**
    - SHAP global importance and beeswarm for LightGBM (always), and for the final model if it is a different one.
    - Reason text for the final model.
11. **Lite model:** B3, including the template file and the ablation.
12. **Nightly check:** for the test period, expand bookings to nights (`occupancy.expand_nights`). Per hotel and night, compare expected cancelled rooms (sum of calibrated p) with actual cancelled rooms, for the final model and the rate table. Report the mean absolute error and the bias in rooms. This checks whether the probabilities add up correctly, which the overbooking plan later depends on.
13. **Predictions file:** `data/processed/predictions.parquet` for **all** bookings, with columns:
    - `booking_id`, `split`, `p_raw`, `p_cal`, `risk_band`, `action`, `reason_1`…`reason_3`, `p_lite`
    - `in_sample` (true for train rows, whose predictions are optimistic)
    - Reasons are needed for valid and test only; train rows may leave them empty to save time.
14. **Save models:** `cancel_model.joblib` (final, calibrated) and `cancel_model_lite.joblib`, each with `_meta.json` holding the feature lists, thresholds, cost assumptions, test metrics, git hash and date.
15. **Figures, tables, summary** (B7–B9).

Runtime target: under 6 minutes for the full run on a laptop, under 60 s with `--quick`. Use `n_jobs=-1` for the random forest and LightGBM.

### Expected results (from a prototype; investigate, don't force, if yours differ by more than about ±0.02 AUC)

| Check | Expected |
| --- | --- |
| Rate-table baseline, test AUC | ≈ 0.68 |
| Logistic regression / random forest / LightGBM (core), test AUC | ≈ 0.84 / 0.84 / 0.845 (tuning may move these by ±0.01) |
| Leakage: random split (core LightGBM) | ≈ 0.91, i.e. ~+0.07 of fake gain |
| Leakage: + country | ≈ 0.88; full set ≈ 0.88 |
| Leakage: + late features only | ≈ 0.845–0.85 (small gain) |
| Leakage: target leak (`reservation_status`) | ≈ 1.00 |
| Lite LightGBM without / with `advance_paid` | ≈ 0.71 / 0.77 |
| Policy value at recovery 0.30, friction 0.15 (test) | act on everyone ≈ €0.63M; rate table ≈ €0.71M; models ≈ €0.99M–1.05M |
| Which model earns most | In the prototype, **logistic regression earned the most despite the lowest AUC of the three**. Your bootstrap decides whether the gap is real; report it either way |

## B7. Figures (`outputs/figures/`, 150 dpi, via `erfp.viz`)

Add the plotting functions to `viz.py` plus `make_model_figures(...)`. Use plain feature names (no `cat__` prefixes) and percentages for rates.

| File | Content |
| --- | --- |
| `model_01_leakage_audit.png` | Horizontal bars of test AUC per scenario, honest bar highlighted, inflation labelled (e.g. "+0.07") |
| `model_02_roc_pr.png` | Test ROC and precision–recall curves: rate table, the three models, lite model |
| `model_03_calibration.png` | Reliability curves, raw vs calibrated, for the final model and LightGBM, with the diagonal; Brier and ECE in the legend |
| `model_04_auc_vs_value.png` | **Headline figure.** x = test AUC, y = test policy value (EUR) at default costs, one labelled point per model, with lines for "act on everyone" and "perfect foresight" |
| `model_05_value_sensitivity.png` | Test value vs friction (recovery 0.30) per model, plus "act on everyone" |
| `model_06_threshold_curve.png` | Final model: test value vs threshold, with `t_medium` and `t_high` marked |
| `model_07_shap_importance.png` | Top 15 original columns by mean absolute SHAP value (LightGBM, and the final model if different, side by side) |
| `model_08_shap_beeswarm.png` | SHAP beeswarm, top 12 one-hot-level features with readable names |
| `model_09_risk_bands.png` | Per hotel: test bookings per band (bars) and actual cancel rate per band (line) |
| `model_10_lite_vs_full.png` | AUC and share of the full model's policy value kept: full, lite, lite + `advance_paid` (hatched, "artifact, not used") |
| `model_11_nightly_check.png` | Resort Hotel, test period: expected vs actual cancelled rooms per night (final model and rate table) |
| `model_12_imbalance.png` | Test AUC and Brier for none / class_weight / smote (logistic regression and LightGBM) |

## B8. Tables and artifacts

`outputs/tables/`:
- `model_split_summary.csv`
- `model_tuning.csv`
- `model_segment_feature.csv`
- `model_imbalance.csv`
- `model_calibration.csv` (method choice and Brier per model)
- `model_reliability.csv`
- `model_comparison.csv` (all test metrics, thresholds and value per model)
- `model_value_sensitivity.csv`
- `model_value_bootstrap.csv`
- `model_leakage_audit.csv`
- `model_shap_global.csv`
- `model_risk_bands.csv` (per hotel × band: bookings, share, actual cancel rate, share of booking value)
- `model_lite.csv`
- `model_nightly_check.csv`
- `model_reason_examples.csv` (10 test bookings: 4 high, 3 medium, 3 low, with p, band, action and reasons)

Other outputs:
- `data/processed/predictions.parquet`
- `outputs/models/cancel_model.joblib` and `cancel_model_lite.joblib`, each with `_meta.json`
- `outputs/templates/booking_log_template.csv`

## B9. Summary section (stage `model`)

Write it with `write_summary_section("model", ...)`. Sections:

1. Run info (UTC, git hash, versions, timing per step)
2. Data and splits (sizes, cancellation rate per split, note on the upward drift)
3. Baseline and tuned models (tuning winners, the segment-feature check)
4. Imbalance comparison (one-sentence conclusion)
5. Calibration (method per model, Brier before and after)
6. **Test results:** `model_comparison` table
7. **Money view:**
   - default-cost values against the reference values
   - thresholds
   - which model is final and why
   - bootstrap CIs
   - the sensitivity table condensed to the winner per (recovery, friction)
   - one plain sentence answering "does the highest-AUC model earn the most?"
8. **Leakage audit** (table, and one sentence per scenario on why it inflates)
9. **What drives cancellations** (top 10 SHAP columns in plain words; flag that `deposit_type = Non Refund` reflects the recording artifact, not the effect of deposits)
10. Risk bands and actions (table; reason examples)
11. Lite model (AUC, value kept, ablation, template path)
12. Nightly check (MAE and bias)
13. Hand-off: files and columns, and which later stages use them:
    - `predictions.parquet` goes to the overbooking/channel plan and the app
    - the thresholds go to the app
    - the lite model goes to the app's upload path
14. Figures (list every file)
15. Deviations and notes

## B10. Notebook and tests

**`notebooks/03_cancellation_model.ipynb`** displays and explains in plain language, with no logic of its own. It loads tables and figures and walks through the following, then is executed in place:
- leakage, then models, then calibration, then the money view (the headline), then explanations, then bands, then the lite model
- 3 sample bookings with their reasons

**`tests/test_model.py`**, run on small data (`--quick` settings or a sample):
1. No column from `columns.leakage`, `columns.late` or `country` in the honest feature matrix.
2. Train/valid/test masks don't overlap; their dates follow `splits`.
3. `rate_table_predict` returns train cell rates, with the overall rate for unseen cells.
4. `policy_value` matches a hand-computed 5-booking example; threshold 1.01 gives 0; threshold 0 equals "act on everyone".
5. `best_threshold` returns a value from the grid, and its value is ≥ the value at every other grid point.
6. `reference_values`: perfect foresight ≥ every model's value on the same data.
7. `risk_bands` gives ordered categories, and `t_high ≥ t_medium` is enforced.
8. One-hot to original column mapping (`cat__deposit_type_Non Refund` → `deposit_type`, `hc_agent__agent_9` → `agent`, `num__lead_time` → `lead_time`).
9. `reason_text` returns at most `n` reasons, all with positive SHAP value, formatted from `reason_labels`.
10. The calibrated model's probabilities lie in [0, 1], and calibration does not change the validation AUC by more than 0.01.
11. `lite_frame` from the template and from the dataset produce the same columns in the same order; the weekend-share check (≥ 99% agreement).
12. The template CSV exists with exactly `lite.template_columns`.
13. `predictions.parquet` has one row per booking (119,208) with `p_cal` in [0, 1] and valid bands.
14. The SMOTE path only resamples training rows (valid and test sizes unchanged).
15. Saved model round-trip: load the joblib file, predict on 100 rows, get identical probabilities.

## B11. Commit plan (do not push)

1. `model: add config, dependencies and template folder`
2. `model: add lite features and booking-log template`
3. `model: add decision values, thresholds and bootstrap`
4. `model: add training, tuning, calibration and leakage audit`
5. `model: add explanations and reason text`
6. `model: add figures`
7. `model: add stage, tests, notebook and summary`
8. `model: update CLAUDE.md completed stages` (add a `model` line under "Completed stages" with the headline numbers)

## B12. Finish and report

Copy every number from the output files, not from memory. Reply with:

1. `pytest` result and the full-run time (per step).
2. Tuning winners (one line per model) and the segment-feature result.
3. `model_comparison` (test): AUC, PR AUC, Brier, ECE, thresholds and policy value per model and baseline, plus the reference values.
4. **Money verdict:** final model, why, bootstrap CI of the value difference vs the highest-AUC model, and the winner per sensitivity setting.
5. The leakage audit table.
6. Top 10 SHAP drivers (plain words).
7. Risk bands table per hotel.
8. Lite model: AUC with and without `advance_paid`, and value kept.
9. Nightly check: MAE and bias.
10. Deviations and notes.
11. Commits.

### Acceptance checklist

- [ ] `python -m erfp model` runs end to end (< 6 min; `--quick` < 60 s)
- [ ] `pytest` passes (prepare + segment + model)
- [ ] Models fit on train only; calibration and thresholds on valid only; test used once
- [ ] Leakage audit shows all 7 scenarios with inflation vs honest
- [ ] Final model chosen by validation money value, with the reason stated; bootstrap CI reported
- [ ] Sensitivity table and the AUC-vs-value figure saved
- [ ] SHAP plots use readable original names; reason text works for test bookings
- [ ] Lite model saved; template CSV written; advance-paid ablation reported and explained
- [ ] `predictions.parquet` covers all 119,208 bookings
- [ ] 12 figures, 15 tables, notebook executed, summary section complete, other sections untouched
