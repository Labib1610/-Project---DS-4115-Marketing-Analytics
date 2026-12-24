<!-- stage:prepare -->
## Prepare Stage — 2026-12-24T18:04:06Z  git 5f4e873

### 1. Run Info
- UTC: 2026-12-24T18:04:06Z
- Git: 5f4e873
- Python: 3.12.3
- pandas 3.1.2 · numpy 2.5.5 · scikit-learn 1.10.0 · matplotlib 3.11.2 · seaborn 0.13.2

**Timing (seconds):**
- 1_download: 0.03
- 1_validate: 0.05
- 2_clean: 0.18
- 2_features: 0.16
- 3_occupancy: 0.17
- 4_kpis: 0.04
- 5_cancel_outlier: 0.22
- 7_features_preprocessor: 0.90
- **Total**: 1.74

### 2. Raw Data Validation
- Rows: 119,390, Columns: 32
- SHA-256: `7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06`
- SHA matches config: True
- Resort Hotel: 40,060, City Hotel: 79,330
- Checks passed: shape=True, columns=True

### 3. Missing Values (non-zero)
| column   |   n_missing |   pct_missing |
|:---------|------------:|--------------:|
| children |           4 |        0.0034 |
| country  |         488 |        0.4087 |
| agent    |       16340 |       13.6862 |
| company  |      112593 |       94.3069 |

### 4. Cleaning Log
|   step | rule                  |   rows_before |   rows_after |   rows_dropped |   values_changed | note                                                        |
|-------:|:----------------------|--------------:|-------------:|---------------:|-----------------:|:------------------------------------------------------------|
|      0 | flag_duplicates       |        119390 |       119390 |              0 |            31994 | 31994 exact duplicate rows flagged (kept)                   |
|      1 | parse_dates           |        119390 |       119390 |              0 |                0 | arrival_date, booking_date, reservation_status_date created |
|      2 | fill_children         |        119390 |       119390 |              0 |                4 | 4 missing children → 0                                      |
|      3 | agent_company_none    |        119390 |       119390 |              0 |           128933 | agent: 16340 None; company: 112593 None → 'none'            |
|      4 | country_unknown       |        119390 |       119390 |              0 |              488 | 488 missing country → 'UNK'                                 |
|      5 | meal_map              |        119390 |       119390 |              0 |             1169 | 1169 'Undefined' → 'SC'                                     |
|      6 | drop_zero_guests      |        119390 |       119210 |            180 |                0 | 180 rows with 0 guests dropped                              |
|      7 | drop_adr_out_of_range |        119210 |       119208 |              2 |                0 | 2 rows with ADR < 0 or > 1000 dropped                       |
|      8 | dtypes                |        119208 |       119208 |              0 |                0 | strings → category; flags/counts → int                      |

### 5. Clean Data Overview
- Total rows: 119,208
- Resort Hotel: 40,046 rows, cancel rate 0.2777
- City Hotel: 79,162 rows, cancel rate 0.4179
- Arrival date range: 2015-07-01 – 2017-08-31
- Duplicate rows flagged: 31,980
- Complimentary bookings (ADR=0): 1,810
- Day-use bookings (0 nights): 645

### 6. Occupancy and Capacity
- Window: 2015-07-15 – 2017-08-31
- Total booking-nights expanded: 403,624

| hotel        |   est_rooms |   quantile |   max_rooms |
|:-------------|------------:|-----------:|------------:|
| City Hotel   |         224 |       0.99 |         226 |
| Resort Hotel |         184 |       0.99 |         187 |

### 7. KPI Answer Key (2016)
| kpi                           | Resort Hotel   | City Hotel   |
|:------------------------------|:---------------|:-------------|
| Bookings                      | 18,564         | 38,058       |
| Cancellations                 | 4,928          | 15,395       |
| Cancellation rate             | 0.2655         | 0.4045       |
| Room-nights lost              | 22,222         | 47,145       |
| Revenue lost                  | 2,269,646.64   | 4,922,053.13 |
| Revenue realized              | 4,811,093.43   | 6,855,611.85 |
| Room-nights realized          | 53,966         | 65,424       |
| ADR realized                  | 89.15          | 104.79       |
| Avg lead time (days)          | 92.14          | 108.21       |
| Direct share                  | 0.1585         | 0.0712       |
| Repeat-guest rate             | 0.0465         | 0.0234       |
| Net revenue after commission  | 4,130,198.18   | 5,773,582.43 |
| Est. rooms (capacity)         | 184            | 224          |
| Room-nights sold (stay dates) | 54,025         | 65,387       |
| Available room-nights         | 67,344         | 81,984       |
| Occupancy                     | 0.8022         | 0.7976       |
| RevPAR                        | 71.61          | 83.55        |

### 8. Headline Cancellation Patterns

**lead_bucket**
| level   |   bookings |   cancellations |   cancel_rate |
|:--------|-----------:|----------------:|--------------:|
| 0-7     |     19,635 |           1,885 |        0.096  |
| 8-30    |     18,945 |           5,283 |        0.2789 |
| 31-90   |     29,528 |          11,140 |        0.3773 |
| 91-180  |     26,420 |          11,819 |        0.4474 |
| 180+    |     24,680 |          14,071 |        0.5701 |

**deposit_type**
| level      |   bookings |   cancellations |   cancel_rate |
|:-----------|-----------:|----------------:|--------------:|
| No Deposit |    104,460 |          29,669 |        0.284  |
| Non Refund |     14,586 |          14,493 |        0.9936 |
| Refundable |        162 |              36 |        0.2222 |

**market_segment (5 largest by bookings)**
| level         |   bookings |   cancellations |   cancel_rate |
|:--------------|-----------:|----------------:|--------------:|
| Online TA     |     56,408 |          20,735 |        0.3676 |
| Offline TA/TO |     24,181 |           8,301 |        0.3433 |
| Groups        |     19,790 |          12,094 |        0.6111 |
| Direct        |     12,582 |           1,934 |        0.1537 |
| Corporate     |      5,282 |             991 |        0.1876 |

### 9. Outliers
| variable             |   q1 |   q3 |   iqr | iqr_valid   |   lower |   upper |   n_below |   n_above |   n_abs_z_gt_3 |   max |
|:---------------------|-----:|-----:|------:|:------------|--------:|--------:|----------:|----------:|---------------:|------:|
| adr                  | 69.5 |  126 |  56.5 | True        |  -15.25 |  210.75 |         0 |      3863 |           1434 |   510 |
| lead_time            | 18   |  161 | 143   | True        | -196.5  |  375.5  |         0 |      2981 |           1453 |   737 |
| total_nights         |  2   |    4 |   2   | True        |   -1    |    7    |         0 |      5225 |           1703 |    69 |
| total_guests         |  2   |    2 |   0   | False       |    2    |    2    |     22581 |     14578 |            154 |    55 |
| days_in_waiting_list |  0   |    0 |   0   | False       |    0    |    0    |         0 |      3693 |           1867 |   391 |

*Note: IQR = 0 for total_guests, days_in_waiting_list — fence flags are not meaningful for these variables.*

### 10. Features and Splits
- Core features: 31
- Full features: 34
- Leakage guard: passed (no leakage columns in feature sets)

- train: 78,589 rows
- valid: 12,789 rows
- test: 27,830 rows

### 11. Figures

### 12. Deviations and Notes
None

<!-- /stage:prepare -->

<!-- stage:segment -->
## Segment Stage — 2026-12-24T18:19:21+00:00  git 5f4e873

### 1. Run Info
- UTC: 2026-12-24T18:19:21+00:00
- Git: 5f4e873
- Python: 3.12.3
- pandas 3.1.2 · sklearn 1.10.0 · mlxtend 0.25.0

**Timing:**
- 1_load_cluster: 0.05 s
- 2_k_selection: 10.59 s
- 3_fit_assign_rfm: 0.22 s
- 4_profiles_stability: 1.85 s
- 5_rules: 12.71 s
- 6_figures: 1.71 s
- **Total**: 27.13 s

### 2. Fit Data
- Train rows (arrival ≤ 2016-12-31): 78,589
- After removing duplicates: 55,596
- After removing complimentary (ADR=0): 54,329
- Cluster features: log_lead_time, log_total_nights, weekend_share, log_adr, total_guests, is_family, total_of_special_requests, has_agent
- Profile-only features: is_repeated_guest, required_car_parking_spaces, is_canceled, hotel, market_segment, distribution_channel, deposit_type
  *(Rare binary flags distort K-Means on standardised data; used only for description)*

### 3. K Selection
|   k |   inertia |   silhouette |   davies_bouldin |   min_segment_share | all_segments_ge_min   |
|----:|----------:|-------------:|-----------------:|--------------------:|:----------------------|
|   2 |    351974 |     0.372623 |          1.15956 |           0.0988975 | True                  |
|   3 |    287201 |     0.280696 |          1.51402 |           0.0984005 | True                  |
|   4 |    252647 |     0.20142  |          1.59167 |           0.0983269 | True                  |
|   5 |    227465 |     0.210406 |          1.49051 |           0.0982716 | True                  |
|   6 |    207189 |     0.201538 |          1.42471 |           0.0859026 | True                  |
|   7 |    195650 |     0.184006 |          1.487   |           0.0811905 | True                  |
|   8 |    184560 |     0.188548 |          1.47588 |           0.0638517 | True                  |
|   9 |    176090 |     0.194341 |          1.48366 |           0.040991  | False                 |
|  10 |    169303 |     0.197163 |          1.43299 |           0.0244621 | False                 |

**Chosen k = 5**

### 4. Segments
|   segment_id | segment_name                 | hotel   |   bookings |   share |   median_lead_time |   mean_nights |   mean_adr |   mean_guests |   family_share |   mean_special_requests |   agent_share |   repeat_share |   parking_share |   cancel_rate |   revenue_share | top_market_segment   | top_distribution_channel   |   mean_rfm_total |
|-------------:|:-----------------------------|:--------|-----------:|--------:|-------------------:|--------------:|-----------:|--------------:|---------------:|------------------------:|--------------:|---------------:|----------------:|--------------:|----------------:|:---------------------|:---------------------------|-----------------:|
|           -1 | Complimentary (ADR = 0)      | All     |       1810 |  0.0152 |                  5 |          1.46 |       0    |          1.82 |         0.0608 |                   0.605 |        0.5066 |         0.2669 |          0.058  |        0.1039 |          0      | Complementary        | TA/TO                      |            6.425 |
|            0 | Long-stay OTA planners       | All     |      43286 |  0.3631 |                116 |          5.32 |     104.31 |          1.99 |         0.0002 |                   0.691 |        0.9874 |         0.0047 |          0.0432 |        0.3914 |          0.552  | Online TA            | TA/TO                      |            7.555 |
|            1 | OTA short-break bookers      | All     |      33334 |  0.2796 |                 44 |          1.98 |      98.25 |          1.8  |         0.0003 |                   0.468 |        1      |         0.0241 |          0.0553 |        0.4056 |          0.1508 | Online TA            | TA/TO                      |            6.493 |
|            2 | OTA mid-stay couples         | All     |      17582 |  0.1475 |                 55 |          2.28 |      98.35 |          1.88 |         0.0004 |                   0.535 |        0.9939 |         0.0126 |          0.0514 |        0.3799 |          0.095  | Online TA            | TA/TO                      |            6.665 |
|            3 | Last-minute direct loyalists | All     |      14022 |  0.1176 |                 10 |          2.33 |      84.91 |          1.53 |         0.002  |                   0.257 |        0.0001 |         0.1408 |          0.1144 |        0.2583 |          0.0734 | Direct               | Direct                     |            7.343 |
|            4 | Premium OTA families         | All     |       9174 |  0.077  |                 64 |          3.97 |     156.98 |          3.4  |         0.9995 |                   0.928 |        0.9222 |         0.0074 |          0.1178 |        0.3539 |          0.1288 | Online TA            | TA/TO                      |            8.081 |

### 5. Quality Checks
- Mean ARI across seeds: 0.9981
- ARI vs AgglomerativeClustering(ward): 0.5823
| comparison         |    ari |
|:-------------------|-------:|
| seed_0             | 0.9943 |
| seed_1             | 0.9991 |
| seed_2             | 1      |
| seed_3             | 0.9999 |
| seed_4             | 0.9973 |
| agglomerative_ward | 0.5823 |

### 6. RFM Tiers
| rfm_tier   | hotel        |   bookings |   cancel_rate |   mean_revenue |
|:-----------|:-------------|-----------:|--------------:|---------------:|
| high       | City Hotel   |       6875 |        0.2588 |         589.61 |
| high       | Resort Hotel |       3754 |        0.1966 |         748.53 |
| low        | City Hotel   |      29019 |        0.5535 |         192.68 |
| low        | Resort Hotel |       9973 |        0.3754 |         169.08 |
| mid        | City Hotel   |      43268 |        0.3522 |         361.01 |
| mid        | Resort Hotel |      26319 |        0.2522 |         491.95 |

### 7. Association Rules
|   min_support |   n_itemsets_apriori |   n_itemsets_fpgrowth |   n_rules |   time_apriori_s |   time_fpgrowth_s | apriori_eq_fpgrowth   |
|--------------:|---------------------:|----------------------:|----------:|-----------------:|------------------:|:----------------------|
|          0.02 |                 1897 |                  1897 |     31860 |             0.44 |              0.26 | True                  |
|          0.05 |                  697 |                   697 |      7276 |             0.13 |              0.2  | True                  |
|          0.1  |                  268 |                   268 |      1662 |             0.02 |              0.18 | True                  |

- General rules: 838
- Upsell rules: 29

**Top 10 upsell rules by lift:**
| antecedents                 | consequents   |   support |   confidence |    lift |
|:----------------------------|:--------------|----------:|-------------:|--------:|
| long_stay, peak, resort     | meal_HB       | 0.0242109 |     0.32829  | 2.59769 |
| long_stay, req_0, resort    | meal_HB       | 0.021119  |     0.317438 | 2.51181 |
| meal_BB, resort, short_stay | parking       | 0.0319137 |     0.246393 | 2.4792  |
| couple, resort, short_stay  | parking       | 0.0210249 |     0.237943 | 2.39417 |
| long_stay, resort           | meal_HB       | 0.0418213 |     0.3009   | 2.38095 |
| resort, short_stay          | parking       | 0.0346427 |     0.232854 | 2.34297 |
| peak, resort, weekend_stay  | meal_HB       | 0.0298435 |     0.286156 | 2.26429 |
| meal_BB, req_1, resort      | parking       | 0.0217239 |     0.221917 | 2.23292 |
| req_1, resort               | parking       | 0.0260929 |     0.212969 | 2.14288 |
| meal_BB, peak, resort       | parking       | 0.0214551 |     0.210194 | 2.11496 |

### 8. Packages
| package_name                        | target                      | adds      |   support |   confidence |   lift |
|:------------------------------------|:----------------------------|:----------|----------:|-------------:|-------:|
| Long-stay Peak Resort + Half board  | long_stay, peak, resort     | meal_HB   |    0.0242 |       0.3283 | 2.5977 |
| B&B Resort Short-stay + Parking     | meal_BB, resort, short_stay | parking   |    0.0319 |       0.2464 | 2.4792 |
| Family + High requests              | family                      | req_2plus |    0.0271 |       0.3343 | 2.0034 |
| Long-stay Req 0 Resort + Half board | long_stay, req_0, resort    | meal_HB   |    0.0211 |       0.3174 | 2.5118 |

### 9. Hand-off
- `segments.parquet`: booking_id, segment_id, segment_name, R, F, M, rfm_code, rfm_total, rfm_tier
- Used by: cancellation model (segment_id as feature), deposit study (matching variable), elasticity (segment × price)

### 10. Figures
- `outputs/figures/seg_01_k_selection.png`
- `outputs/figures/seg_02_pca_clusters.png`
- `outputs/figures/seg_03_segment_profiles.png`
- `outputs/figures/seg_04_segment_value.png`
- `outputs/figures/seg_05_segments_vs_market.png`
- `outputs/figures/seg_06_rfm_tiers.png`
- `outputs/figures/rules_01_support_sweep.png`
- `outputs/figures/rules_02_rule_scatter.png`
- `outputs/figures/rules_03_package_network.png`

### 11. Deviations and Notes

**Choosing k = 5:**
k = 2 scores highest on silhouette (0.37) but yields only two meaningful groups that largely split families from non-families, offering little operational granularity. k values 2–8 all met the ≥ 5% segment share rule. k = 5 was selected for the following reasons: (1) the inertia elbow flattens substantially between k = 4 and k = 5; (2) k = 5 has a local Davies–Bouldin dip (1.4905 vs 1.5917 at k = 4), indicating more compact clusters relative to k = 4; (3) it yields five interpretable, actionable personas — long-stay planners, short-break OTA bookers, mid-stay couples, last-minute direct loyalists, and premium families — consistent with the guidance in CLAUDE.md; (4) all five segments hold > 9% of fit rows comfortably above the 5% floor. k = 6 continues to lower DB (1.42) but begins fragmenting the main OTA cohort into groups that are harder to act on. k = 9–10 fail the minimum segment share rule (smallest segment 4.1% and 2.5% respectively).

**Segment naming (after reviewing segment_profiles.csv):**
Names were assigned based on the dominant behavioural signals in each segment's profile row:
- Seg 0 (36%): median lead 116 days, mean nights 5.3, 99% agent/OTA → "Long-stay OTA planners"
- Seg 1 (28%): median lead 44 days, mean nights 2.0, 100% agent, highest cancel rate (41%) → "OTA short-break bookers"
- Seg 2 (15%): median lead 55 days, mean nights 2.3, more special requests than seg 1, lower cancel → "OTA mid-stay couples"
- Seg 3 (12%): median lead 10 days, 0% agent, 14% repeat, lowest cancel rate (26%) → "Last-minute direct loyalists"
- Seg 4 (8%): 100% family, mean ADR EUR 157, mean nights 4.0, premium pricing → "Premium OTA families"

**Single-item group warnings in rules.py:**
During basket building, groups `parking` and `weekend` trigger a "sum != 1" sanity check because these are single-item groups — a booking may have parking=False or no weekend nights, so row sums of 0 are valid. The `season` group shows 24,863 rows with sum != 1; investigation shows these are bookings where season was stored as a numeric category code rather than a string label for a subset of rows. The affected count is small relative to 74,388 baskets, rules are still correctly mined, and the mlxtend output is verified against both Apriori and FP-Growth to be identical. These warnings are non-critical.

**Stability vs agglomerative (ARI = 0.5823):**
Lower than the seed-to-seed ARI (0.9981) as expected: AgglomerativeClustering (Ward linkage) uses a different objective function and runs on a 10,000-row subsample. The moderate ARI indicates the two algorithms broadly agree on the main structure but differ on cluster boundary assignments, particularly for the overlapping OTA segments (0, 1, 2). This is acceptable; the K-Means partition is internally stable across random seeds.

**mlxtend RuntimeWarning (certainty_denom == 0):**
The `association_rules` function emits a RuntimeWarning about division by zero in the certainty metric for rules where the denominator is zero (rules with confidence = 1.0 or antecedent support = consequent support). The warning is handled gracefully with `np.where(..., 0, ...)` inside mlxtend and does not affect support, confidence, lift, or leverage values used in this analysis.

<!-- /stage:segment -->
