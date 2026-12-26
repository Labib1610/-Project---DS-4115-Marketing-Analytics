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



# Part B — Current task

None. The `forecast` stage instructions will be added here. Until then, do not start new stages or change existing outputs.
