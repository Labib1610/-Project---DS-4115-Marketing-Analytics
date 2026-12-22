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
│   └── pipeline.py
├── notebooks/
│   └── 01_data_kpis_eda.ipynb
├── tests/
│   └── test_prepare.py
├── data/
│   ├── raw/             hotel_bookings.csv (ignored), MANIFEST.json, .gitkeep
│   └── processed/       bookings_clean.parquet, occupancy_nightly.parquet (ignored), .gitkeep
├── outputs/
│   ├── tables/          audit_raw.csv, cleaning_log.csv, cancel_rates.csv, outliers.csv,
│   │                    feature_sets.csv, split_sizes.csv
│   ├── figures/         eda_01_… to eda_13_… (.png)
│   ├── sheets/          kpi_monthly.csv, occupancy_monthly.csv, channel_assumptions.csv,
│   │                    capacity.csv, kpi_check.csv
│   └── summary.md
└── sheets/              .gitkeep (the user later adds the exported Google Sheets .xlsx)
```

## Commands

```bash
source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python -m erfp prepare [--force-download] [--no-figures]
pytest
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_kpis_eda.ipynb
```

## Data facts (verified on the raw file)

- 119,390 rows × 32 columns; SHA-256 in `config.yaml`.
- pandas reads the literal string `NULL` as missing: `agent` 16,340 missing, `company` 112,593, `country` 488, `children` 4.
- `is_canceled = 1` covers `Canceled` (43,017) and `No-Show` (1,207) in `reservation_status`.
- 31,994 exact duplicate rows (likely group bookings entered as identical lines): real rooms, keep and flag them.
- 180 bookings have zero guests; one ADR is negative; one ADR is 5,400; 1,959 have ADR = 0; 715 have zero nights.
- Each row is treated as one room (the data has no room-count column).

---

# Part B — Current task: data preparation, KPIs and EDA (stage `prepare`)

When finished, reply with the report in B10.

## B1. Goal

Turn the raw CSV into:

1. one trusted analysis table (`data/processed/bookings_clean.parquet`) with engineered features;
2. a nightly occupancy table and a capacity estimate per hotel;
3. KPI tables, including CSVs for Google Sheets and a Python answer key for the Sheets KPIs;
4. 13 EDA figures and supporting tables;
5. the feature sets, preprocessor builder and time split that the cancellation model will use;
6. tests, a narrative notebook and the `prepare` section of `outputs/summary.md`.

Everything runs with `python -m erfp prepare`.

## B2. Setup

```bash
source .venv/bin/activate
python --version                  # must be >= 3.10; report it
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Create `data/raw/.gitkeep`, `data/processed/.gitkeep`, `sheets/.gitkeep`. Commit: `prepare: scaffold repository`.

## B3. Modules (`src/erfp/`) — required public API

### `config.py`
- `ROOT: Path` — repo root (walk up to the folder containing `pyproject.toml`).
- `load_config() -> dict` — reads `config.yaml` once (`functools.lru_cache`).
- `resolve(rel: str) -> Path` — absolute path under `ROOT`.
- `out_dir(kind: str) -> Path` — `kind` in `processed | tables | figures | sheets | models`; creates the folder.
- I/O helpers `save_csv(df, path, index=False)`, `save_parquet(df, path)`, `read_parquet(path)`, `save_json(obj, path)`: create parent folders, log path and row count.
- `get_logger(name) -> logging.Logger` — one format, set once: `%(asctime)s | %(levelname)s | %(name)s | %(message)s`, INFO.
- `timed(step: str)` — context manager logging the duration and storing it in `TIMINGS: dict[str, float]`.

### `data.py`
- `sha256(path) -> str`.
- `download_raw(force: bool = False) -> Path` — skip if `data.raw_file` exists with the expected SHA-256. Otherwise download `data.url` with `requests` (timeout 60 s, stream to a temp file, then move). On failure, try `kaggle datasets download -d <data.kaggle_dataset> -p data/raw --unzip` via `subprocess` only if the `kaggle` command and `~/.kaggle/kaggle.json` exist. If both fail, raise a clear error telling the user to download `hotel_bookings.csv` from Kaggle into `data/raw/`. Write `data/raw/MANIFEST.json`: source, URL, SHA-256, rows, columns, UTC time, `sha_matches_config`. If the SHA differs but shape and columns are correct, warn and continue.
- `load_raw() -> pd.DataFrame` — `pd.read_csv` with default NA handling.
- `validate_raw(df) -> dict` — shape = `expected_rows × expected_cols`, the 32 expected column names in order, hotel counts (Resort 40,060; City 79,330); raise `ValueError` on shape/column failure; return check results.
- `audit_table(df) -> pd.DataFrame` — per column: `column, dtype, n_missing, pct_missing, n_unique, min, max, example`.

### `clean.py`
`clean(df) -> tuple[pd.DataFrame, pd.DataFrame]` → `(clean_df, cleaning_log)`. Rules **in this order**, each adding a log row `step, rule, rows_before, rows_after, rows_dropped, values_changed, note`:

| Step | Rule | Expected effect |
| --- | --- | --- |
| 0 | `flag_duplicates`: `is_duplicate_row = df.duplicated(keep="first")` on raw columns, before any change | 31,994 flagged |
| 1 | `parse_dates`: `arrival_month` (1–12), `arrival_date`, `booking_date = arrival_date − lead_time days`, `reservation_status_date` to datetime | — |
| 2 | `fill_children`: missing → 0, int | 4 changed |
| 3 | `agent_company_none`: missing → `cleaning.none_label`; others → integer ID as string (`"9"`) | 16,340 / 112,593 changed |
| 4 | `country_unknown`: missing → `cleaning.unknown_country` | 488 changed |
| 5 | `meal_map`: `cleaning.meal_map` (`Undefined` → `SC`) | 1,169 changed |
| 6 | `drop_zero_guests`: adults + children + babies = 0 | 180 dropped |
| 7 | `drop_adr_out_of_range`: `adr < adr_min` or `adr > adr_max` | 2 dropped |
| 8 | `dtypes`: strings → `category`; flags and counts → int | — |

Result: **119,208 rows** (Resort 40,046; City 79,162). Leakage columns stay in the clean table for descriptive KPIs (e.g. no-shows) but never become features.

### `features.py`
- `add_features(df) -> pd.DataFrame` — vectorised: `total_nights`, `total_guests`, `weekend_share` (0 if no nights); `revenue = adr × total_nights`, `revenue_realized`, `revenue_lost`; `is_family`, `has_agent`, `has_company`; `prior_cancel_rate` (previous cancellations ÷ (previous cancellations + previous completed), 0 if no history) and `has_history`; `season` (`engineered.seasons`); `lead_bucket` (ordered categorical from `engineered.lead_bins/lead_labels`); `month_sin`, `month_cos`; `year`, `year_month` (`YYYY-MM` of arrival), `arrival_week_start` (Monday); flags `is_complimentary` (adr = 0), `is_day_use` (total_nights = 0).
- `feature_sets() -> dict` — `{"core": …, "full": …}` with `numeric`, `categorical`, `high_cardinality` from `config.features`; `core` drops `core_exclude`. Calls `assert_no_leakage`.
- `assert_no_leakage(columns) -> None` — raises if a leakage column or the target is present.
- `build_preprocessor(feature_set="core", model_kind="tree") -> ColumnTransformer` with `set_output(transform="pandas")`: `linear` = `log1p` (`FunctionTransformer`) on `features.log1p` then `StandardScaler` on all numeric; `tree` = numeric passthrough; categorical `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`; each high-cardinality column its own `OneHotEncoder(max_categories=k, handle_unknown="infrequent_if_exist", sparse_output=False)`. Returned unfitted.
- `time_split(df) -> dict[str, pd.Series]` — boolean masks `train`, `valid`, `test` on `arrival_date` from `splits`.

### `occupancy.py`
- `expand_nights(df, stayed_only: bool) -> pd.DataFrame` — one row per booking-night (`hotel, date, adr, is_canceled`), fully vectorised (`np.repeat` of the index by `total_nights`; offsets `np.arange(n) - np.repeat(starts, total_nights)`); zero-night bookings give no rows.
- `nightly_occupancy(df) -> pd.DataFrame` — per `hotel, date` within `occupancy.window_start…window_end`, every date present (fill 0): `rooms_booked`, `rooms_stayed`, `revenue_stayed`.
- `estimate_capacity(occ) -> pd.DataFrame` — `hotel, est_rooms` (`capacity_quantile` of `rooms_stayed`, rounded int), `quantile`, `max_rooms`. Expected ≈ 184 (Resort), ≈ 224 (City).
- `monthly_occupancy(occ) -> pd.DataFrame` — Sheets format (B4).

### `kpis.py`
- `monthly_kpis(df)`, `channel_assumptions()`, `kpi_check(kpi_monthly, occ_monthly, channel_assumptions, capacity)` — formats in B4.
- `cancel_rate_table(df)` — long format `dimension, level, hotel, bookings, cancellations, cancel_rate` for `lead_bucket, deposit_type, market_segment, distribution_channel, customer_type, season, is_repeated_guest, meal`, and `country` (15 countries with most bookings); `hotel` = each hotel and `All`.
- `outlier_table(df)` — for `adr, lead_time, total_nights, total_guests, days_in_waiting_list`: `variable, q1, q3, iqr, lower, upper, n_below, n_above, n_abs_z_gt_3, max`.
- `export_sheets(...) -> list[Path]` — writes the five CSVs of B4.

### `viz.py`
- `HOTEL_COLORS = {"Resort Hotel": "#2a9d8f", "City Hotel": "#e76f51"}`, `set_style()`, `savefig(fig, name) -> Path` (150 dpi, tight, closes figure).
- One function per figure in B5, each returning a `Figure`; `make_eda_figures(...) -> list[Path]`. `Agg` backend.

### `pipeline.py` and `__main__.py`
- `pipeline.py`: a `STAGES` dict mapping stage name → function; `run_prepare(force_download: bool, figures: bool)`; `write_summary_section(stage: str, markdown: str)` (marker replacement as in rule 9); `main(argv=None)` with `argparse` subcommands (only `prepare` now; later stages add theirs).
- `__main__.py`: calls `pipeline.main()`.

## B4. Google Sheets exports — exact formats

Comma separator, `.` decimal, header row, no index, money 2 decimals, rates 6 decimals; in `kpi_check.csv` every value is rounded to 6 decimals (`est_rooms` stays an integer). **Column order must be exactly as listed** (the user's Sheets steps use column letters).

**`outputs/sheets/kpi_monthly.csv`** — hotel × arrival month × market segment, sorted by hotel, year_month, market_segment:

A `hotel` · B `year` (arrival) · C `year_month` · D `market_segment` · E `bookings` · F `cancellations` (sum of `is_canceled`, includes no-shows) · G `room_nights_booked` · H `room_nights_lost` · I `revenue_booked` · J `revenue_realized` · K `revenue_lost` · L `lead_time_sum` · M `repeat_guests`

**`outputs/sheets/occupancy_monthly.csv`** — hotel × stay month, window only:

A `hotel` · B `year` (stay) · C `year_month` · D `rooms_sold` (Σ rooms_stayed) · E `room_revenue` (Σ revenue_stayed) · F `days_in_window`

**`outputs/sheets/channel_assumptions.csv`** — A `market_segment` · B `commission_rate`

**`outputs/sheets/capacity.csv`** — A `hotel` · B `est_rooms` · C `quantile` · D `max_rooms`

**`outputs/sheets/kpi_check.csv`** — A `kpi` · B `Resort Hotel` · C `City Hotel`; exactly these 17 rows in this order, for `kpi.check_year` (booking KPIs by **arrival** year, occupancy KPIs by **stay** dates):

| # | kpi | Formula per hotel |
| --- | --- | --- |
| 1 | Bookings | Σ bookings |
| 2 | Cancellations | Σ cancellations |
| 3 | Cancellation rate | 2 ÷ 1 |
| 4 | Room-nights lost | Σ room_nights_lost |
| 5 | Revenue lost | Σ revenue_lost |
| 6 | Revenue realized | Σ revenue_realized |
| 7 | Room-nights realized | Σ room_nights_booked − 4 |
| 8 | ADR realized | 6 ÷ 7 |
| 9 | Avg lead time (days) | Σ lead_time_sum ÷ 1 |
| 10 | Direct share | Σ bookings with market_segment = "Direct" ÷ 1 |
| 11 | Repeat-guest rate | Σ repeat_guests ÷ 1 |
| 12 | Net revenue after commission | Σ revenue_realized × (1 − commission_rate of its segment) |
| 13 | Est. rooms (capacity) | est_rooms |
| 14 | Room-nights sold (stay dates) | Σ rooms_sold over the year |
| 15 | Available room-nights | 13 × Σ days_in_window over the year |
| 16 | Occupancy | 14 ÷ 15 |
| 17 | RevPAR | Σ room_revenue over the year ÷ 15 |

Compute `kpi_check` **from the four exported tables after rounding**, so it reproduces the Sheets formulas exactly.

Sanity values from a preliminary run (2016): Resort 18,564 bookings, 4,928 cancellations (26.5%), ADR realized ≈ 89.15, direct share ≈ 15.9%; City 38,058 bookings, 15,395 cancellations (40.5%), ADR realized ≈ 104.79, direct share ≈ 7.1%. `kpi_monthly.csv` ≈ 328 rows.

## B5. EDA figures (`outputs/figures/`)

Clear title, labelled axes with units, hotel colours, `n=` or value labels where useful.

| File | Content |
| --- | --- |
| `eda_01_bookings_by_month.png` | Per hotel (2 panels): monthly bookings, stays, cancellations by arrival month |
| `eda_02_cancel_rate_by_lead_bucket.png` | Cancellation rate by lead-time bucket, grouped by hotel |
| `eda_03_cancel_rate_by_deposit_type.png` | By deposit type with `n=`; subtitle "Raw comparison — confounded; tested causally later" |
| `eda_04_cancel_rate_by_market_segment.png` | By market segment, sorted by bookings, with `n=` |
| `eda_05_cancel_rate_by_customer_type.png` | By customer type |
| `eda_06_adr_by_month.png` | ADR box plots by arrival month, hue = hotel, excluding ADR = 0 |
| `eda_07_adr_by_room_type.png` | ADR box plots by reserved room type, hue = hotel |
| `eda_08_booking_funnel.png` | Per hotel: booked → not cancelled → checked out, with Canceled vs No-Show split |
| `eda_09_correlation_heatmap.png` | Pearson correlation of numeric features + `is_canceled`, lower triangle, annotated |
| `eda_10_cancel_rate_top_countries.png` | Top 15 countries by bookings; subtitle: country is recorded less reliably for cancelled bookings |
| `eda_11_nightly_occupancy.png` | Per hotel: 7-day rolling rooms booked vs stayed per night, line at `est_rooms` |
| `eda_12_outlier_boxplots.png` | Box plots of ADR, lead time, total nights, total guests |
| `eda_13_revenue_realized_vs_lost.png` | Per hotel: monthly revenue realized vs lost (stacked bars) by arrival month |

## B6. Tables (`outputs/tables/`)

`audit_raw.csv`, `cleaning_log.csv`, `cancel_rates.csv`, `outliers.csv`, `feature_sets.csv` (`feature, kind, in_core, in_full, is_late`), `split_sizes.csv` (`split, hotel, rows, cancel_rate, first_arrival, last_arrival`; hotel includes `All`).

## B7. The `prepare` stage

`python -m erfp prepare [--force-download] [--no-figures]`, each step in `timed(...)` with row counts logged:

1. Download, validate, audit raw data.
2. `clean` → `add_features` → save `bookings_clean.parquet` and `cleaning_log.csv`.
3. `nightly_occupancy` → save `occupancy_nightly.parquet`; `estimate_capacity`.
4. KPI tables and `export_sheets`.
5. `cancel_rate_table`, `outlier_table`.
6. Figures (unless `--no-figures`).
7. Preprocessor smoke test: core/full × linear/tree, fit on train, transform valid, assert no NaN, log output widths; write `feature_sets.csv`, `split_sizes.csv`.
8. Write the `prepare` section of `outputs/summary.md` (B8).

Target: under 60 seconds.

## B8. Summary section (`outputs/summary.md`, stage `prepare`)

Generated with `DataFrame.to_markdown()`:

1. **Run info** — UTC time, short git hash, Python and pandas/numpy/scikit-learn/matplotlib/seaborn versions, runtime per step and total.
2. **Raw data validation** — rows, columns, SHA-256 and match, hotel counts, checks passed.
3. **Missing values** — non-zero rows of the audit.
4. **Cleaning log**.
5. **Clean data overview** — rows and cancellation rate per hotel, arrival date range, counts of duplicate / complimentary / day-use flags.
6. **Occupancy and capacity** — window, booking-nights expanded, capacity table.
7. **KPI answer key (2016)** — `kpi_check`.
8. **Headline cancellation patterns** — by lead bucket, deposit type, five largest market segments (All hotels).
9. **Outliers**.
10. **Features and splits** — core/full counts, leakage guard result, preprocessor widths, split sizes.
11. **Figures** — list of the 13 paths.
12. **Deviations and notes** — the code writes "None"; edit manually at the end (B10).

## B9. Notebook and tests

**`notebooks/01_data_kpis_eda.ipynb`** — reads the outputs (first cell runs `python -m erfp prepare` via `subprocess` if they are missing). Sections, each with a short interpretation written from the actual numbers: purpose; raw audit; cleaning log; clean overview; occupancy and capacity (eda_11); KPIs (kpi_check, eda_13, eda_01); cancellation patterns (eda_02–05, eda_10); prices and outliers (eda_06, eda_07, eda_12); correlations and funnel (eda_09, eda_08); features, leakage guard and splits; what the next stage uses. Build with `nbformat`, execute in place with `nbconvert`, commit with outputs.

**`tests/test_prepare.py`** — session fixture that builds the clean table from the raw file (download if needed); CSV tests skip with a clear message if outputs are missing. Required:

1. Raw file 119,390 × 32, expected columns, SHA matches (or manifest says not and shape/columns pass).
2. Cleaning log: 180 dropped (zero guests), 2 dropped (ADR), 119,208 rows; Resort 40,046, City 79,162.
3. No missing `children, agent, company, country`; no `Undefined` meal.
4. Cancellation rate Resort 0.2777, City 0.4179 (± 0.001).
5. Feature sets: no leakage or target; core excludes `country, booking_changes, days_in_waiting_list`; every feature exists in the clean table.
6. Preprocessor: core/full × linear/tree fit on train, transform valid, no NaN.
7. Time split: disjoint, covers all rows, max(train) < min(valid) < min(test).
8. Occupancy: `rooms_stayed ≤ rooms_booked` every night; capacity Resort 180–190, City 218–230.
9. KPIs: Σ bookings in `kpi_monthly.csv` = clean rows; `kpi_check.csv` has the 17 labels in order; recomputing all 17 from the four Sheets CSVs in pandas matches `kpi_check.csv` (relative error ≤ 1e-6).
10. Sheets CSVs have exactly the B4 columns in order.

## B10. Finish and report

1. Run `python -m erfp prepare`, `pytest`, and execute the notebook. Fix failures.
2. Edit "Deviations and notes" in the `prepare` section of `outputs/summary.md`: results that differ from expected values here, decisions this file did not specify, anything the user should know ("None" if nothing).
3. Set the README workflow row "Data preparation, KPIs, EDA" to "done".
4. Commit in logical steps (`prepare: add config and I/O helpers`, `prepare: add data download and validation`, `prepare: add cleaning rules and engineered features`, `prepare: add nightly occupancy and capacity`, `prepare: add KPI tables and Sheets exports`, `prepare: add EDA figures`, `prepare: add feature sets, preprocessor and time split`, `prepare: add pipeline, tests, notebook and summary`). Do not push.
5. Reply with: Python version and install status; `pytest` result; runtime of `prepare`; the directory tree (excluding `.venv`, caches, `*.egg-info`); the full "Deviations and notes"; the list of commits.

### Acceptance checklist

- [ ] `python -m erfp prepare` runs from a fresh clone (no raw file) in under 60 s
- [ ] `pytest` passes
- [ ] 119,208 clean rows; Resort 40,046 / City 79,162; cancellation 27.77% / 41.79%
- [ ] Capacity ≈ 184 / ≈ 224
- [ ] Five Sheets CSVs with exact columns; `kpi_check.csv` reproducible from them
- [ ] 13 figures readable
- [ ] Notebook executed with outputs saved
- [ ] Summary section complete, including Deviations and notes
- [ ] No raw/processed data or `.venv` committed
