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
│   └── pipeline.py
├── notebooks/
│   ├── 01_data_kpis_eda.ipynb
│   └── 02_segments_and_packages.ipynb
├── tests/
│   ├── test_prepare.py
│   └── test_segment.py
├── data/
│   ├── raw/             hotel_bookings.csv (ignored), MANIFEST.json, .gitkeep
│   └── processed/       bookings_clean.parquet, occupancy_nightly.parquet, segments.parquet (ignored), .gitkeep
├── outputs/
│   ├── tables/          prepare: audit_raw, cleaning_log, cancel_rates, outliers, feature_sets, split_sizes
│   │                    segment: seg_k_selection, segment_profiles, segment_stability, segment_vs_market,
│   │                             rfm_summary, rules_sweep, rules_general, rules_upsell, rules_by_group, packages
│   ├── figures/         eda_01…eda_13, sheets_*, seg_01…seg_06, rules_01…rules_03 (.png)
│   ├── sheets/          kpi_monthly.csv, occupancy_monthly.csv, channel_assumptions.csv,
│   │                    capacity.csv, kpi_check.csv
│   └── summary.md
├── outputs/models/      segmenter.joblib (ignored; re-created by the pipeline)
└── sheets/              kpis.xlsx (exported Google Sheets workbook)
```

## Commands

```bash
source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python -m erfp prepare [--force-download] [--no-figures]
python -m erfp segment [--no-figures]
pytest
jupyter nbconvert --to notebook --execute --inplace notebooks/<notebook>.ipynb
```

## Completed stages

- `prepare` (data preparation, KPIs, EDA): done and verified — 119,208 clean rows; capacity 184 / 224; Google Sheets KPI check all OK. Do not change its outputs unless Part B asks.
- `segment` (guest segmentation and package rules): done — k = 5 (mean seed ARI 0.998); five behaviour-based segments (early-planning long stays, weekday short stays, weekend breaks, last-minute direct & corporate, family holidays); 3 packages (one per upsell item: half board, parking, high requests); Apriori = FP-Growth; `segments.parquet` 119,208 rows. Do not change its outputs unless Part B asks.

## Data facts (verified on the raw file)

- 119,390 rows × 32 columns; SHA-256 in `config.yaml`.
- pandas reads the literal string `NULL` as missing: `agent` 16,340 missing, `company` 112,593, `country` 488, `children` 4.
- `is_canceled = 1` covers `Canceled` (43,017) and `No-Show` (1,207) in `reservation_status`.
- 31,994 exact duplicate rows (likely group bookings entered as identical lines): real rooms, keep and flag them.
- 180 bookings have zero guests; one ADR is negative; one ADR is 5,400; 1,959 have ADR = 0; 715 have zero nights.
- Each row is treated as one room (the data has no room-count column).

---


# Part B — Current task: guest segmentation and package rules (stage `segment`)

When finished, reply with the report in B11.

## B1. Goal

Answer two business questions with the Week 3 and Week 4 techniques:

1. **Who are our guests?** Group bookings by behaviour (adapted RFM scoring + K-Means), check the groups are stable and meaningful, and describe each group in plain words. Every booking gets a segment label that later stages reuse (cancellation model feature, matching variable in the deposit study, elasticity by segment).
2. **Which extras go together?** Treat each stayed booking as a basket of choices and mine association rules (Apriori and FP-Growth) to propose 3–4 sellable packages.

Everything runs with `python -m erfp segment`, which reads `data/processed/bookings_clean.parquet` from the `prepare` stage.

## B2. Setup

1. Append to `requirements.txt`, then install:

   ```
   # ---- segmentation and package rules ----
   mlxtend>=0.23
   networkx>=3.2
   ```
2. Append this block to `config.yaml` exactly (values are decisions already made; code reads them from here):

   ```yaml
   segmentation:
     # Behavioural features used for clustering (computed in segment.py).
     cluster_features: [log_lead_time, log_total_nights, weekend_share, log_adr,
                        total_guests, is_family, total_of_special_requests, has_agent]
     # Rare yes/no features distort K-Means on standardised data; they are used
     # only to describe segments, not to form them.
     profile_only: [is_repeated_guest, required_car_parking_spaces, is_canceled,
                    hotel, market_segment, distribution_channel, deposit_type]
     fit_on: train                 # arrival_date <= splits.train_end
     exclude_duplicates: true      # fit on de-duplicated rows so group bookings do not dominate
     exclude_complimentary: true   # ADR = 0 stays get their own label, not a cluster
     k_range: [2, 10]
     min_segment_share: 0.05       # every chosen segment must hold >= 5% of fit rows
     n_init: 10
     silhouette_sample: 15000
     stability_seeds: [0, 1, 2, 3, 4]
     agglomerative_sample: 10000
     chosen_k: null                # set after reviewing k selection (B4.4)
     names: {}                     # segment_id -> plain name, set after reviewing profiles (B4.6)
   rfm:
     # R: shorter lead time = higher score (more committed); F: prior completed stays;
     # M: booking value (adr x total_nights). Quantile cut-points fitted on the train period.
     r_bins: 5
     m_bins: 5
     f_edges: [0, 1, 2]            # 0 -> 1, 1 -> 2, >= 2 -> 3
     tiers: {low: [3, 6], mid: [7, 9], high: [10, 13]}
   rules:
     basket_source: stayed         # non-cancelled bookings only
     min_support_sweep: [0.02, 0.05, 0.10]
     min_support: 0.02             # used for the final rule set
     general: {min_confidence: 0.4, min_lift: 1.2}
     # Extras are rare (parking ~10%, half board ~13%), so upsell rules need a lower
     # confidence floor and a higher lift floor.
     upsell: {min_confidence: 0.2, min_lift: 1.5}
     upsell_items: [parking, meal_HB, meal_FB, req_2plus]
     max_antecedent_len: 3
     n_packages: 4
   ```
3. Small change to the `prepare` stage: add a stable integer `booking_id` (0…n−1 in clean-table order, assigned right after cleaning) to `bookings_clean.parquet`, rerun `python -m erfp prepare`, and confirm every number in its summary section is unchanged and its tests still pass.

Commit: `segment: add config, dependencies and booking_id`.

## B3. Item groups (used by `rules.py`)

Items within a group are **mutually exclusive**, so no rule can be trivially true (e.g. "2+ requests → any request").

| Group | Items |
| --- | --- |
| meal | `meal_BB`, `meal_HB`, `meal_FB`, `meal_SC` |
| parking | `parking` (required_car_parking_spaces > 0) |
| requests | `req_0`, `req_1`, `req_2plus` |
| stay length | `short_stay` (1–2 nights), `medium_stay` (3–4), `long_stay` (5+) |
| weekend | `weekend_stay` (any weekend night) |
| party | `solo` (1 adult, no children), `couple` (2 adults, no children), `family` (children or babies > 0), `group_adults` (3+ adults, no children) |
| season | `peak`, `shoulder`, `off` (from `engineered.seasons`) |
| hotel | `resort`, `city` |
| room | `room_A`, `room_D`, `room_E`, `room_other` |

Rules whose antecedent and consequent share an item group are dropped. Zero-night (day-use) bookings are excluded from baskets.

## B4. `src/erfp/segment.py` — required public API

1. `cluster_matrix(df) -> pd.DataFrame` — builds `segmentation.cluster_features`: `log_lead_time = log1p(lead_time)`, `log_total_nights = log1p(total_nights)`, `log_adr = log1p(adr)`, others as in the clean table. No target or leakage column may appear (call `assert_no_leakage`).
2. `fit_mask(df) -> pd.Series` — rows used for fitting: train period, and (per config) not `is_duplicate_row`, not `is_complimentary`.
3. `select_k(X_fit) -> pd.DataFrame` — for each k in `k_range`: inertia, silhouette (on a `silhouette_sample` random sample, seed from config), Davies–Bouldin, smallest segment share, `all_segments_ge_min` (bool). Fits `StandardScaler` then `KMeans(n_init, random_state=seed)`.
4. **Choosing k (you, Claude Code, do this once):** run `select_k`, then choose k among values where `all_segments_ge_min` is true, balancing the elbow, a high silhouette, a low Davies–Bouldin index and interpretability (prefer 4–5 if they qualify and are interpretable). Write the value into `config.yaml` (`segmentation.chosen_k`) and record the reasoning in the summary's "Deviations and notes". A preliminary run on this data (≈54,300 fit rows) gave modest silhouettes (≈0.18–0.37) and every k from 2 to 7 meeting the 5% rule; k = 2 scores best on silhouette but is too coarse to act on (it mostly splits families from everyone else), while k = 5 has a local Davies–Bouldin dip and interpretable groups. Treat this only as a guide.
5. `fit_segments(df) -> dict` — fits scaler + K-Means with `chosen_k` on the fit rows; **relabels clusters by descending size** (segment 0 = largest) so ids are stable; returns `{"scaler", "kmeans", "features", "k", "n_fit_rows", "fit_max_arrival"}`; saved to `outputs/models/segmenter.joblib`.
6. `assign_segments(df, model) -> pd.DataFrame` — `booking_id, segment_id, segment_name` for **every** booking; complimentary bookings get `segment_id = -1`, name "Complimentary (ADR = 0)". Names come from `segmentation.names`; if a name is missing use `"Segment {id}"`. **Naming (you do this once):** after the first run, read `segment_profiles.csv`, give each segment a short plain name grounded in its numbers (e.g. "Last-minute direct couples"), write them to `segmentation.names`, rerun.
7. `rfm_scores(df) -> pd.DataFrame` — `booking_id, R, F, M, rfm_code` ("R-F-M"), `rfm_total`, `rfm_tier`; quantile cut-points for R and M fitted on train-period rows and applied to all; R reversed (shortest lead time = 5).
8. `segment_profiles(df_with_segments) -> pd.DataFrame` — per segment (and per segment × hotel): bookings, share, median lead time, mean nights, mean ADR, mean guests, family share, mean special requests, agent share, repeat-guest share, parking share, cancellation rate, revenue share, top market segment, top distribution channel, mean `rfm_total`.
9. `stability(X_fit, k) -> pd.DataFrame` — Adjusted Rand Index between the seed-42 labels and each seed in `stability_seeds`; plus ARI between K-Means and `AgglomerativeClustering(linkage="ward")` on an `agglomerative_sample` subsample.
10. `segment_vs_market(df_with_segments) -> pd.DataFrame` — cross-tab of segment × `market_segment`, row-normalised.

Save `data/processed/segments.parquet` with `booking_id, segment_id, segment_name, R, F, M, rfm_code, rfm_total, rfm_tier`.

## B5. `src/erfp/rules.py` — required public API

1. `build_baskets(df) -> pd.DataFrame` — boolean item matrix from B3 for stayed, non-day-use bookings; also returns item → group mapping.
2. `support_sweep(baskets) -> pd.DataFrame` — for each `min_support_sweep` value: number of frequent itemsets by Apriori and by FP-Growth (must be equal), number of general rules, runtime of each algorithm.
3. `mine_rules(baskets, min_support) -> pd.DataFrame` — Apriori itemsets (antecedent length ≤ `max_antecedent_len`) → `association_rules`; adds `antecedent_groups`, `consequent_group`; drops rules sharing an item group; columns: antecedents (as readable strings), consequents, support, confidence, lift, leverage, conviction.
4. `general_rules(rules)` and `upsell_rules(rules)` — filters from `rules.general` and `rules.upsell` (upsell = single consequent in `upsell_items`). **Remove redundant rules:** drop a rule when a rule with the same consequent and a subset antecedent has lift within 5% of it.
5. `rules_by_group(baskets) -> pd.DataFrame` — top 3 non-redundant upsell rules (by lift) within each season (`peak`, `shoulder`, `off`) and within each segment (join on booking_id).
6. `propose_packages(upsell) -> pd.DataFrame` — the top `n_packages` non-redundant upsell rules with support ≥ `min_support`, preferring different consequents; columns: `package_name` (generated from items, e.g. "Peak long-stay resort + Half board"), `target` (antecedent in words), `adds` (consequent), support, confidence, lift, `bookings_matching` (count).

A preliminary run found ≈2,250 frequent itemsets at 2% support and upsell rules such as long peak-season resort stays → half board (lift ≈ 2.6) and short resort stays → parking (lift ≈ 2.3); treat as a guide only.

## B6. Figures (`outputs/figures/`)

Same style rules as before (titles, units, hotel colours where hotels appear, 150 dpi).

| File | Content |
| --- | --- |
| `seg_01_k_selection.png` | Three panels vs k: inertia (elbow), silhouette, Davies–Bouldin; chosen k marked; k failing the 5% rule shown hollow |
| `seg_02_pca_clusters.png` | PCA (2 components) scatter of a 10,000-row fit sample coloured by segment, with explained-variance % in axis labels |
| `seg_03_segment_profiles.png` | Heatmap: segments × profile features, coloured by standardised mean, annotated with raw means |
| `seg_04_segment_value.png` | Per segment: share of bookings, cancellation rate, share of revenue (grouped bars), split by hotel |
| `seg_05_segments_vs_market.png` | Heatmap of the row-normalised segment × market_segment cross-tab |
| `seg_06_rfm_tiers.png` | Bookings and cancellation rate by RFM tier, by hotel |
| `rules_01_support_sweep.png` | Itemsets and rules vs min support; Apriori vs FP-Growth runtime |
| `rules_02_rule_scatter.png` | Support vs confidence for all rules, colour = lift; upsell rules highlighted, top 5 labelled |
| `rules_03_packages.png` | Horizontal bar chart of the proposed packages: label `target → add-on`, bar = lift, confidence and support annotated (replaces the earlier networkx graph) |

## B7. Tables (`outputs/tables/`)

`seg_k_selection.csv`, `segment_profiles.csv` (overall and by hotel), `segment_stability.csv`, `segment_vs_market.csv`, `rfm_summary.csv` (by tier and hotel: bookings, cancellation rate, mean revenue), `rules_sweep.csv`, `rules_general.csv` (top 50 by lift), `rules_upsell.csv` (all non-redundant), `rules_by_group.csv`, `packages.csv`.

## B8. The `segment` stage

`python -m erfp segment [--no-figures]`, each step in `timed(...)`:

1. Load clean table; build cluster matrix; fit mask (log row counts: train, minus duplicates, minus complimentary).
2. `select_k` → `seg_k_selection.csv`. If `chosen_k` is null, stop with a clear message asking for k to be set (first run only).
3. `fit_segments` → model; `assign_segments`; `rfm_scores`; save `segments.parquet`.
4. Profiles, stability, segment × market, RFM summary.
5. Baskets, support sweep, rules, upsell, by-group rules, packages.
6. Figures (unless `--no-figures`).
7. Write the `segment` section of `outputs/summary.md` (B9).

Target runtime: under 90 seconds.

## B9. Summary section (stage `segment`)

1. **Run info** — time, git hash, versions (add mlxtend), runtime per step.
2. **Fit data** — rows in train period, after removing duplicates, after removing complimentary; features used; features kept for profiling only and why.
3. **Choosing k** — the k-selection table, chosen k and the reasoning.
4. **Segments** — profile table (overall), sizes by hotel, plain-language one-line description of each segment.
5. **Quality checks** — stability ARI per seed and mean; ARI vs agglomerative; what the cross-tab with market segments shows (one or two sentences).
6. **RFM** — tier summary table and how tiers relate to cancellation.
7. **Association rules** — support sweep table (Apriori = FP-Growth check), counts of general and upsell rules, top 10 upsell rules.
8. **Packages** — the packages table with a one-line pitch for each.
9. **Hand-off** — `segments.parquet` columns and which later stages use them.
10. **Figures** — list.
11. **Deviations and notes** — the code writes "None"; you edit it at the end (include the k choice reasoning and naming).

Format numbers as in the prepare section (thousands separators, rates to 4 decimals, no scientific notation).

## B10. Notebook and tests

**`notebooks/02_segments_and_packages.ipynb`** — reads outputs (runs the stage if missing). Sections, each with a short interpretation from the actual numbers: why segment bookings (not customers); features and why rare flags are profile-only; choosing k (seg_01); segments and personas (seg_02, seg_03, profile table); value of each segment (seg_04); data-driven vs the hotel's own labels (seg_05); stability; RFM tiers (seg_06); baskets and item groups; support sweep and Apriori vs FP-Growth (rules_01); rules (rules_02); packages (rules_03, packages table); what later stages use. Build with `nbformat`, execute in place, commit with outputs.

**`tests/test_segment.py`** — fixtures read `segments.parquet`, the model and tables (skip with a clear message if missing). Required:

1. `segments.parquet` has one row per clean booking, unique `booking_id`, no missing values.
2. Every complimentary booking has `segment_id = -1`; no non-complimentary booking does.
3. Model metadata: `fit_max_arrival ≤ splits.train_end`; `n_fit_rows` equals the count from `fit_mask`.
4. Cluster features contain no leakage column and not the target.
5. `chosen_k` lies within `k_range`, and every non-complimentary segment holds ≥ `min_segment_share` of the fit rows.
6. Segment ids are ordered by descending fit-row size.
7. `seg_k_selection.csv` covers every k in `k_range`; inertia decreases with k.
8. Stability: mean ARI across seeds ≥ 0.7 (if not, the test should fail and the summary should explain).
9. RFM: R, F, M within their ranges; `rfm_total = R + F + M`; Spearman correlation between `lead_time` and R is negative.
10. Rules: Apriori and FP-Growth itemset counts are equal at every swept support; every upsell rule has a single consequent in `upsell_items`, confidence ≥ 0.2 and lift ≥ 1.5; no rule's antecedent and consequent share an item group.
11. `packages.csv` has `n_packages` rows, each with support ≥ `min_support`.
12. The `segment` section exists in `outputs/summary.md` and the `prepare` section is unchanged.

## B11. Finish and report

1. Run `python -m erfp segment` (twice: once to see k selection, once after setting `chosen_k` and `names`), `pytest`, and execute the notebook. Fix failures.
2. Edit "Deviations and notes" in the `segment` section.
3. Set the README workflow row "Segmentation and package rules" to "done" with its command.
4. Update Part A of this file: add `segment` to "Completed stages" with a one-line result.
5. Commit in logical steps (`segment: add RFM scoring and clustering`, `segment: add profiles and stability checks`, `segment: add baskets and association rules`, `segment: add package proposals`, `segment: add figures`, `segment: add stage, tests, notebook and summary`). Do not push.
6. Reply with: `pytest` result; runtime; the k-selection table and chosen k with reasoning; the segment names with sizes and cancellation rates; mean stability ARI and ARI vs agglomerative; the top 5 upsell rules; the packages table; the full "Deviations and notes"; the list of commits.

### Acceptance checklist

- [ ] `python -m erfp segment` runs end to end in under 90 s
- [ ] `pytest` passes (prepare tests included)
- [ ] Every booking has a segment; complimentary = −1; ids ordered by size
- [ ] k chosen with documented reasoning; all segments ≥ 5% of fit rows
- [ ] Stability mean ARI ≥ 0.7
- [ ] Apriori and FP-Growth agree; no same-group or redundant rules
- [ ] 3–4 packages with plain names and pitches
- [ ] 9 figures readable; notebook executed with outputs
- [ ] Summary section complete; prepare section unchanged
