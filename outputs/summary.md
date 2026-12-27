<!-- stage:prepare -->
## Prepare Stage — 2026-12-24T18:49:51Z  git c19ffed

### 1. Run Info
- UTC: 2026-12-24T18:49:51Z
- Git: c19ffed
- Python: 3.12.3
- pandas 3.1.2 · numpy 2.5.5 · scikit-learn 1.10.0 · matplotlib 3.11.2 · seaborn 0.13.2

**Timing (seconds):**
- 1_download: 0.02
- 1_validate: 0.04
- 2_clean: 0.17
- 2_features: 0.11
- 3_occupancy: 0.14
- 4_kpis: 0.04
- 5_cancel_outlier: 0.21
- 6_figures: 2.79
- 7_features_preprocessor: 0.94
- **Total**: 4.47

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
- `outputs/figures/eda_01_bookings_by_month.png`
- `outputs/figures/eda_02_cancel_rate_by_lead_bucket.png`
- `outputs/figures/eda_03_cancel_rate_by_deposit_type.png`
- `outputs/figures/eda_04_cancel_rate_by_market_segment.png`
- `outputs/figures/eda_05_cancel_rate_by_customer_type.png`
- `outputs/figures/eda_06_adr_by_month.png`
- `outputs/figures/eda_07_adr_by_room_type.png`
- `outputs/figures/eda_08_booking_funnel.png`
- `outputs/figures/eda_09_correlation_heatmap.png`
- `outputs/figures/eda_10_cancel_rate_top_countries.png`
- `outputs/figures/eda_11_nightly_occupancy.png`
- `outputs/figures/eda_12_outlier_boxplots.png`
- `outputs/figures/eda_13_revenue_realized_vs_lost.png`
- `outputs/figures/sheets_cancel_rate_by_month.png`
- `outputs/figures/sheets_kpi_check.png`
- `outputs/figures/sheets_occupancy_by_month.png`
- `outputs/figures/sheets_revenue_lost_by_segment.png`

### 12. Deviations and Notes
None

<!-- /stage:prepare -->

<!-- stage:segment -->
## Segment Stage — 2026-12-24T19:03:57+00:00  git cef818d

### 1. Run Info
- UTC: 2026-12-24T19:03:57+00:00
- Git: cef818d
- Python: 3.12.3
- pandas 3.1.2 · sklearn 1.10.0 · mlxtend 0.25.0

**Timing:**
- 1_load_cluster: 0.05 s
- 2_k_selection: 10.34 s
- 3_fit_assign_rfm: 0.22 s
- 4_profiles_stability: 1.86 s
- 5_rules: 16.28 s
- 6_figures: 1.64 s
- **Total**: 30.40 s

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
|   segment_id | segment_name                             | hotel   |   bookings |   share |   median_lead_time |   mean_nights |   mean_adr |   adr_per_guest |   mean_guests |   mean_weekend_share |   no_weekend_share |   family_share |   mean_special_requests |   agent_share |   repeat_share |   parking_share |   resort_share |   non_refund_share |   groups_share |   cancel_rate |   revenue_share | top_market_segment   | top_distribution_channel   |   mean_rfm_total |
|-------------:|:-----------------------------------------|:--------|-----------:|--------:|-------------------:|--------------:|-----------:|----------------:|--------------:|---------------------:|-------------------:|---------------:|------------------------:|--------------:|---------------:|----------------:|---------------:|-------------------:|---------------:|--------------:|----------------:|:---------------------|:---------------------------|-----------------:|
|           -1 | Complimentary (ADR = 0)                  | All     |       1810 |  0.0152 |                  5 |          1.46 |       0    |            0    |          1.82 |               0.1314 |             0.7746 |         0.0608 |                   0.605 |        0.5066 |         0.2669 |          0.058  |         0.4083 |             0      |         0.1287 |        0.1039 |          0      | Complementary        | TA/TO                      |            6.425 |
|            0 | Early-planning long stays (agent-booked) | All     |      43286 |  0.3631 |                116 |          5.32 |     104.31 |           54.05 |          1.99 |               0.2728 |             0.1631 |         0.0002 |                   0.691 |        0.9874 |         0.0047 |          0.0432 |         0.3864 |             0.0903 |         0.1134 |        0.3914 |          0.552  | Online TA            | TA/TO                      |            7.555 |
|            1 | Weekday short stays (agent-booked)       | All     |      33334 |  0.2796 |                 44 |          1.98 |      98.25 |           58.86 |          1.8  |               0.0141 |             0.9542 |         0.0003 |                   0.468 |        1      |         0.0241 |          0.0553 |         0.23   |             0.19   |         0.2031 |        0.4056 |          0.1508 | Online TA            | TA/TO                      |            6.493 |
|            2 | Weekend breaks (agent-booked)            | All     |      17582 |  0.1475 |                 55 |          2.28 |      98.35 |           55.71 |          1.88 |               0.693  |             0      |         0.0004 |                   0.535 |        0.9939 |         0.0126 |          0.0514 |         0.2312 |             0.1355 |         0.2249 |        0.3799 |          0.095  | Online TA            | TA/TO                      |            6.665 |
|            3 | Last-minute direct & corporate           | All     |      14022 |  0.1176 |                 10 |          2.33 |      84.91 |           60.42 |          1.53 |               0.2172 |             0.6003 |         0.002  |                   0.257 |        0.0001 |         0.1408 |          0.1144 |         0.4975 |             0.1396 |         0.2759 |        0.2583 |          0.0734 | Direct               | Direct                     |            7.343 |
|            4 | Family holidays                          | All     |       9174 |  0.077  |                 64 |          3.97 |     156.98 |           46.2  |          3.4  |               0.2677 |             0.3496 |         0.9995 |                   0.928 |        0.9222 |         0.0074 |          0.1178 |         0.4222 |             0.0007 |         0.0063 |        0.3539 |          0.1288 | Online TA            | TA/TO                      |            8.081 |

**Segment names (justified by the numbers above):**
- **0 — Early-planning long stays (agent-booked)**: median lead 116 days, mean 5.32 nights, weekend-night share 0.27 (no-weekend share 0.16), family share 0.00, ADR/guest 54.05, agent share 0.99, repeat share 0.00, top market Online TA, cancel rate 0.3914.
- **1 — Weekday short stays (agent-booked)**: median lead 44 days, mean 1.98 nights, weekend-night share 0.01 (no-weekend share 0.95), family share 0.00, ADR/guest 58.86, agent share 1.00, repeat share 0.02, top market Online TA, cancel rate 0.4056.
- **2 — Weekend breaks (agent-booked)**: median lead 55 days, mean 2.28 nights, weekend-night share 0.69 (no-weekend share 0.00), family share 0.00, ADR/guest 55.71, agent share 0.99, repeat share 0.01, top market Online TA, cancel rate 0.3799.
- **3 — Last-minute direct & corporate**: median lead 10 days, mean 2.33 nights, weekend-night share 0.22 (no-weekend share 0.60), family share 0.00, ADR/guest 60.42, agent share 0.00, repeat share 0.14, top market Direct, cancel rate 0.2583.
- **4 — Family holidays**: median lead 64 days, mean 3.97 nights, weekend-night share 0.27 (no-weekend share 0.35), family share 1.00, ADR/guest 46.20, agent share 0.92, repeat share 0.01, top market Online TA, cancel rate 0.3539.

*"Agent-booked" covers online agents, offline agents and groups (market segments Online TA, Offline TA/TO and Groups), as distinct from the direct/corporate segment 3.*

**Resort Hotel only:**
|   segment_id | segment_name                             | hotel        |   bookings |   share |   median_lead_time |   mean_nights |   mean_adr |   adr_per_guest |   mean_guests |   mean_weekend_share |   no_weekend_share |   family_share |   mean_special_requests |   agent_share |   repeat_share |   parking_share |   resort_share |   non_refund_share |   groups_share |   cancel_rate |   revenue_share | top_market_segment   | top_distribution_channel   |   mean_rfm_total |
|-------------:|:-----------------------------------------|:-------------|-----------:|--------:|-------------------:|--------------:|-----------:|----------------:|--------------:|---------------------:|-------------------:|---------------:|------------------------:|--------------:|---------------:|----------------:|---------------:|-------------------:|---------------:|--------------:|----------------:|:---------------------|:---------------------------|-----------------:|
|           -1 | Complimentary (ADR = 0)                  | Resort Hotel |        739 |  0.0185 |                 10 |          1.58 |       0    |            0    |          2.23 |               0.1106 |             0.7686 |         0.0609 |                   0.51  |        0.5494 |         0.1854 |          0.0853 |              1 |             0      |         0.1407 |        0.111  |          0      | Online TA            | TA/TO                      |            6.038 |
|            0 | Early-planning long stays (agent-booked) | Resort Hotel |      16726 |  0.4177 |                122 |          6.77 |     100.3  |           51.57 |          1.96 |               0.2822 |             0.0766 |         0      |                   0.718 |        0.972  |         0.01   |          0.0885 |              1 |             0.044  |         0.1152 |        0.3315 |          0.6355 | Online TA            | TA/TO                      |            7.616 |
|            1 | Weekday short stays (agent-booked)       | Resort Hotel |       7667 |  0.1915 |                 14 |          1.91 |      84.74 |           48.5  |          1.79 |               0.0212 |             0.9309 |         0      |                   0.642 |        1      |         0.0481 |          0.1692 |              1 |             0.038  |         0.1183 |        0.2346 |          0.0805 | Online TA            | TA/TO                      |            6.971 |
|            2 | Weekend breaks (agent-booked)            | Resort Hotel |       4065 |  0.1015 |                 28 |          2.13 |      84.68 |           46.71 |          1.85 |               0.7078 |             0      |         0.0002 |                   0.614 |        0.9941 |         0.0342 |          0.1562 |              1 |             0.0603 |         0.2032 |        0.2711 |          0.0469 | Online TA            | TA/TO                      |            6.635 |
|            3 | Last-minute direct & corporate           | Resort Hotel |       6976 |  0.1742 |                  7 |          2.37 |      71.62 |           46.82 |          1.6  |               0.214  |             0.5959 |         0.0016 |                   0.246 |        0.0001 |         0.1323 |          0.1773 |              1 |             0.0635 |         0.2911 |        0.1717 |          0.0849 | Direct               | Direct                     |            7.165 |
|            4 | Family holidays                          | Resort Hotel |       3873 |  0.0967 |                 67 |          4.8  |     163.32 |           46.66 |          3.53 |               0.2707 |             0.2667 |         0.9997 |                   0.853 |        0.897  |         0.0108 |          0.2006 |              1 |             0.001  |         0.0096 |        0.3599 |          0.1523 | Online TA            | TA/TO                      |            8.189 |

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
|          0.02 |                 2275 |                  2275 |     39914 |             0.55 |              0.27 | True                  |
|          0.05 |                  819 |                   819 |      8674 |             0.17 |              0.21 | True                  |
|          0.1  |                  297 |                   297 |      1814 |             0.06 |              0.19 | True                  |

- General rules: 960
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
- Distinct upsell items with a qualifying rule: 3 (meal_HB, parking, req_2plus). One package per added item.
- No upsell rule met the confidence/lift thresholds for: meal_FB (too rare to form a reliable rule).

| package_name                       | target                      | adds                                          |   support |   confidence |   lift |
|:-----------------------------------|:----------------------------|:----------------------------------------------|----------:|-------------:|-------:|
| Long-stay Peak Resort + Half board | long_stay, peak, resort     | meal_HB                                       |    0.0242 |       0.3283 | 2.5977 |
| B&B Resort Short-stay + Parking    | meal_BB, resort, short_stay | parking                                       |    0.0319 |       0.2464 | 2.4792 |
| Family Ready bundle                | family                      | pre-arranged cot, extra bed, connecting rooms |    0.0271 |       0.3343 | 2.0034 |

**Package target match — share of each segment's Resort Hotel bookings matching the target:**
| package_name                       | adds                                          |   Early-planning long stays (agent-booked) |   Weekday short stays (agent-booked) |   Weekend breaks (agent-booked) |   Last-minute direct & corporate |   Family holidays | top_segment                              |
|:-----------------------------------|:----------------------------------------------|-------------------------------------------:|-------------------------------------:|--------------------------------:|---------------------------------:|------------------:|:-----------------------------------------|
| Long-stay Peak Resort + Half board | meal_HB                                       |                                     0.4065 |                               0.0017 |                          0.0017 |                           0.0197 |            0.3199 | Early-planning long stays (agent-booked) |
| B&B Resort Short-stay + Parking    | parking                                       |                                     0.0003 |                               0.6525 |                          0.5349 |                           0.6054 |            0.2368 | Weekday short stays (agent-booked)       |
| Family Ready bundle                | pre-arranged cot, extra bed, connecting rooms |                                     0      |                               0      |                          0.0003 |                           0.0017 |            1      | Family holidays                          |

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
- `outputs/figures/rules_03_packages.png`

### 11. Deviations and Notes
- **Choice of k = 5.** k = 2 scores highest on silhouette but splits only families from everyone else and is too coarse to act on. k = 5 sits at the inertia elbow, has a local Davies-Bouldin dip versus k = 4, keeps every segment well above the 5% floor, and yields five interpretable, behaviour-based groups. k >= 9 breaks the 5% rule.
- **RFM recency is lead time reversed.** The R score is built from lead time (shorter lead -> higher R), and lead time is itself one of the strongest drivers of cancellation (see the prepare-stage lead-bucket table). So the relationship between RFM tier and cancellation rate shown above is partly built in by construction, not an independent finding — high-R (short-lead) bookings cancel less largely because short-lead bookings cancel less.
- **ARI vs agglomerative is lower than seed-to-seed ARI.** This is expected: Ward linkage optimises a different objective and runs on a subsample, so moderate agreement still indicates a stable core structure.

<!-- /stage:segment -->

<!-- stage:model -->
## Model Stage — 2026-12-26T13:16:46+00:00  git 3c9d569

### 1. Run Info
- UTC: 2026-12-26T13:16:46+00:00  (quick=False)
- Git: 3c9d569
- Python 3.12.3 · scikit-learn 1.10.0 · lightgbm 4.7.0
- Timing (s): {'1_load': 0.06, '2_baseline': 0.04, '3_tune': 38.02, '4_segment_check': 2.48, '5_imbalance': 11.67, '6_calibrate': 1.87, '7_decisions': 0.23, '8_test_eval': 16.55, '9_leakage': 4.86, '10_explain': 1.42, '11_lite': 3.93, '12_nightly': 0.46, '13_predictions': 12.65, '14_save': 0.32, '15_figures': 2.19}

### 2. Data and Splits
| split   |   bookings |   cancel_rate |
|:--------|-----------:|--------------:|
| train   |      78589 |        0.3622 |
| valid   |      12789 |        0.3345 |
| test    |      27830 |        0.4116 |

*Cancellation rate drifts upward over time (train→valid→test); splits are by arrival date, so the test period is genuinely harder.*

### 3. Baseline and Tuned Models
- **logreg**: C=10.0
- **random_forest**: n_estimators=300, min_samples_leaf=10, max_features=0.3
- **lightgbm**: num_leaves=15, min_child_samples=50, best_iteration=232

**Segment-feature check** (validation AUC):
|   with_segment |   without_segment |   auc_diff |
|---------------:|------------------:|-----------:|
|        0.87842 |           0.87906 |   -0.00064 |

### 4. Imbalance Comparison
| model    | imbalance    |   test_auc |   brier |   mean_pred |
|:---------|:-------------|-----------:|--------:|------------:|
| logreg   | none         |     0.8362 |  0.1592 |      0.3719 |
| logreg   | class_weight |     0.8358 |  0.1614 |      0.4582 |
| logreg   | smote        |     0.8354 |  0.1614 |      0.4553 |
| lightgbm | none         |     0.8436 |  0.1622 |      0.364  |
| lightgbm | class_weight |     0.8428 |  0.1587 |      0.4378 |
| lightgbm | smote        |     0.8414 |  0.1604 |      0.3868 |

*AUC barely moves across none/class_weight/smote while calibration (Brier) and mean predicted probability worsen with resampling — so we calibrate instead of resampling and keep `none`.*

### 5. Calibration
| model         | method   |   brier_before |   brier_after |
|:--------------|:---------|---------------:|--------------:|
| logreg        | isotonic |         0.131  |        0.1289 |
| random_forest | isotonic |         0.1296 |        0.128  |
| lightgbm      | isotonic |         0.128  |        0.1253 |

### 6. Test Results
| model         |   roc_auc |   pr_auc |   brier |    ece |   t_medium |   t_high |       test_value |   precision@t_medium |   recall@t_medium |   f1@t_medium |
|:--------------|----------:|---------:|--------:|-------:|-----------:|---------:|-----------------:|---------------------:|------------------:|--------------:|
| rate_table    |    0.6833 |   0.6387 |  0.199  | 0.0442 |       0.24 |     0.35 | 705130           |               0.4531 |            0.9472 |        0.613  |
| logreg        |    0.835  |   0.7984 |  0.1591 | 0.028  |       0.29 |     0.45 |      1.04799e+06 |               0.6627 |            0.7628 |        0.7092 |
| random_forest |    0.8371 |   0.7936 |  0.1619 | 0.0555 |       0.28 |     0.42 |      1.01434e+06 |               0.7101 |            0.7188 |        0.7144 |
| lightgbm      |    0.8427 |   0.8001 |  0.159  | 0.0436 |       0.35 |     0.54 |      1.03223e+06 |               0.7066 |            0.7037 |        0.7052 |

### 7. Money View
- Reference values (test): act on everyone €628,985; perfect foresight €1,791,433; act on no one €0.
- Final model: **random_forest** — chosen by highest validation policy value at the default costs (recovery 0.3, friction 0.15).
- **AUC ranking did not predict money ranking.** The model with the clearly higher AUC (LightGBM) earned no more money than logreg: value difference €16,673 [-914, 35,178] — the 95% CI includes 0. Two models with near-equal AUC (logreg vs random forest) differed by €34,580 [16,362, 55,009], a CI that excludes 0. So AUC did not rank the models by money.
- **The choice was fairly clear on the validation window.** random_forest won 87% of the validation bootstrap resamples, so it is a solid pick for the data we used to choose. The money ranking then flipped on test (logreg earned most) not because of noise but because the 3-month **winter** validation window (Jan–Mar) does not represent the summer test demand or the upward cancellation drift. We keep **random_forest** as the final model (no switching after seeing the test set); a later stage chooses the model over several validation windows so the selection sees more than one season.

**Validation bootstrap (choice certainty):**
| model         |   p_best |   valid_value_mean |   valid_value_lo |   valid_value_hi |
|:--------------|---------:|-------------------:|-----------------:|-----------------:|
| random_forest |     0.87 |             220111 |           205090 |           236871 |
| lightgbm      |     0.13 |             217355 |           202577 |           233379 |
| logreg        |     0    |             209292 |           194816 |           225377 |

**Pairwise bootstrap differences (test):**
| model_a       | model_b       |   value_diff_mean |   value_diff_lo |   value_diff_hi | value_ci_excludes_0   |   auc_diff_mean |   auc_diff_lo |   auc_diff_hi | auc_ci_excludes_0   |
|:--------------|:--------------|------------------:|----------------:|----------------:|:----------------------|----------------:|--------------:|--------------:|:--------------------|
| logreg        | random_forest |           34579.8 |       16362.2   |        55009.5  | True                  |          -0.002 |        -0.005 |         0.001 | False               |
| logreg        | lightgbm      |           16673.2 |        -914.376 |        35178.3  | False                 |          -0.008 |        -0.01  |        -0.005 | True                |
| random_forest | lightgbm      |          -17906.7 |      -33425.6   |        -2978.16 | True                  |          -0.006 |        -0.007 |        -0.004 | True                |

**Sensitivity — winner per (recovery, friction):**
|   recovery |   friction | model    |       test_value |   share_of_perfect |
|-----------:|-----------:|:---------|-----------------:|-------------------:|
|        0.2 |       0.05 | lightgbm | 895477           |              0.75  |
|        0.2 |       0.1  | logreg   | 698660           |              0.585 |
|        0.2 |       0.15 | logreg   | 577560           |              0.484 |
|        0.2 |       0.2  | logreg   | 506063           |              0.424 |
|        0.2 |       0.3  | logreg   | 407292           |              0.341 |
|        0.3 |       0.05 | lightgbm |      1.4576e+06  |              0.814 |
|        0.3 |       0.1  | lightgbm |      1.25271e+06 |              0.699 |
|        0.3 |       0.15 | logreg   |      1.04799e+06 |              0.585 |
|        0.3 |       0.2  | logreg   | 924524           |              0.516 |
|        0.3 |       0.3  | logreg   | 759095           |              0.424 |
|        0.5 |       0.05 | lightgbm |      2.6486e+06  |              0.887 |
|        0.5 |       0.1  | lightgbm |      2.33252e+06 |              0.781 |
|        0.5 |       0.15 | lightgbm |      2.14644e+06 |              0.719 |
|        0.5 |       0.2  | logreg   |      1.91095e+06 |              0.64  |
|        0.5 |       0.3  | logreg   |      1.62592e+06 |              0.545 |

### 8. Leakage Audit
| scenario           |   test_auc |   pr_auc |   brier |   n_train |   n_test | baseline     |   inflation |
|:-------------------|-----------:|---------:|--------:|----------:|---------:|:-------------|------------:|
| honest             |     0.8436 |   0.8124 |  0.1622 |     78589 |    27830 | honest       |      0      |
| honest_dedup       |     0.7954 |   0.6663 |  0.1772 |     55596 |    21850 | honest       |     -0.0482 |
| late_features      |     0.8501 |   0.8188 |  0.1597 |     78589 |    27830 | honest       |      0.0065 |
| with_country       |     0.8844 |   0.8451 |  0.1473 |     78589 |    27830 | honest       |      0.0408 |
| full               |     0.8872 |   0.8498 |  0.1453 |     78589 |    27830 | honest       |      0.0436 |
| random_split       |     0.8978 |   0.869  |  0.1187 |     89406 |    29802 | honest       |      0.0542 |
| random_split_dedup |     0.845  |   0.7041 |  0.1336 |     65421 |    21807 | honest_dedup |      0.0496 |
| target_leak        |     1      |   1      |  0      |     78589 |    27830 | honest       |      0.1564 |

**The main leak is time, not duplicates.** Random splitting lifts AUC by about +0.054 on the full data and +0.050 after de-duplication — a similar ~+0.05–0.06 either way. So the inflation comes from training on the future (the test period cancels more; the upward drift is handed to the model), not from duplicate rows.
Duplicates instead inflate the *honest* score itself: honest 0.844 vs honest_dedup 0.795, because identical group-cancellation rows that appear in both train and test are trivially easy to predict. The de-duplicated honest AUC (~0.80) is the most conservative read of real skill.

- *honest*: time split, core honest features — the headline number.
- *honest_dedup*: honest, but fitted/evaluated on de-duplicated rows — removes the easy duplicate group cancellations, so it sits below honest.
- *late_features*: adds booking_changes/waiting-list (known only near arrival) — small gain.
- *with_country / full*: country leaks outcome (PRT cancels far more) — inflates AUC.
- *random_split*: shuffles time → trains on the future (and on duplicate twins) — big fake gain vs honest.
- *random_split_dedup*: random split with duplicates removed — still inflated vs honest_dedup, confirming the time shuffle itself is the leak.
- *target_leak*: reservation_status encodes the outcome — AUC ≈ 1.0.

### 9. What Drives Cancellations
| feature                     |   mean_abs_shap |
|:----------------------------|----------------:|
| deposit_type                |          1.5279 |
| required_car_parking_spaces |          0.6218 |
| total_of_special_requests   |          0.5478 |
| agent                       |          0.304  |
| lead_time                   |          0.2953 |
| market_segment              |          0.25   |
| prior_cancel_rate           |          0.2364 |
| customer_type               |          0.2001 |
| adr                         |          0.0841 |
| month_cos                   |          0.0458 |

*`deposit_type = Non Refund` is the strongest signal, but it reflects a recording artifact (93% duplicates, mostly City/Groups), not the effect of taking a deposit.*

### 10. Risk Bands and Actions
| hotel        | band   |   bookings |   share |   cancel_rate |   value_share |
|:-------------|:-------|-----------:|--------:|--------------:|--------------:|
| City Hotel   | high   |       7377 |  0.3862 |        0.7578 |        0.4045 |
| City Hotel   | low    |      10509 |  0.5502 |        0.2125 |        0.5228 |
| City Hotel   | medium |       1216 |  0.0637 |        0.4663 |        0.0728 |
| Resort Hotel | high   |       2454 |  0.2812 |        0.7262 |        0.3423 |
| Resort Hotel | low    |       5725 |  0.6559 |        0.1728 |        0.576  |
| Resort Hotel | medium |        549 |  0.0629 |        0.5373 |        0.0817 |
- **low**: Standard confirmation
- **medium**: Reconfirmation message 7 days before arrival
- **high**: Ask for an advance or offer a free date change

**Reason examples (test bookings):**
|   booking_id | hotel        | split   |   is_canceled |   p_cal | risk_band   | action                                         | reason_1             | reason_2              | reason_3              |
|-------------:|:-------------|:--------|--------------:|--------:|:------------|:-----------------------------------------------|:---------------------|:----------------------|:----------------------|
|        10745 | Resort Hotel | test    |             1 |   0.483 | high        | Ask for an advance or offer a free date change | Booked 63 days ahead | Agent: 240            | Booked via: Online TA |
|        10746 | Resort Hotel | test    |             1 |   0.74  | high        | Ask for an advance or offer a free date change | Special requests: 0  | Booked via: Online TA | Booked 94 days ahead  |
|        10749 | Resort Hotel | test    |             1 |   0.764 | high        | Ask for an advance or offer a free date change | Special requests: 0  | Booked via: Online TA | Booked 69 days ahead  |
|        10750 | Resort Hotel | test    |             1 |   0.69  | high        | Ask for an advance or offer a free date change | Special requests: 0  | Booked 177 days ahead | Agent: 240            |
|        10747 | Resort Hotel | test    |             1 |   0.342 | medium      | Reconfirmation message 7 days before arrival   | Agent: 240           | Booked via: Online TA | Parking requested: 0  |
|        10760 | Resort Hotel | test    |             1 |   0.342 | medium      | Reconfirmation message 7 days before arrival   | Special requests: 0  | Booked via: Online TA | weekend_share: 1.0    |
|        10761 | Resort Hotel | test    |             1 |   0.342 | medium      | Reconfirmation message 7 days before arrival   | Special requests: 0  | Booked via: Online TA | weekend_share: 1.0    |
|        10748 | Resort Hotel | test    |             1 |   0.213 | low         | Standard confirmation                          | Booked 48 days ahead | Special requests: 0   | Parking requested: 0  |
|        10753 | Resort Hotel | test    |             1 |   0.075 | low         | Standard confirmation                          | Special requests: 0  | Booked via: Online TA | Parking requested: 0  |
|        10777 | Resort Hotel | test    |             1 |   0.213 | low         | Standard confirmation                          | Special requests: 0  | Booked via: Online TA | Booked 26 days ahead  |

### 11. Lite Model
- Chosen: lightgbm (calibration isotonic).
- Test AUC — LightGBM 0.7071, logreg 0.6793, chosen 0.6978.
- With advance_paid (artifact, not used): 0.7761.
- Value kept vs the full model: 82.0%.
- Template: `outputs/templates/booking_log_template.csv`. `room_rate` is in the hotel's own currency; weekend nights follow the Bangladesh weekend (Thursday and Friday nights, `lite.template_weekend_nights`).

### 12. Nightly Check
| hotel        |   mae_final |   bias_final |   mae_rate |   bias_rate |   nights |
|:-------------|------------:|-------------:|-----------:|------------:|---------:|
| City Hotel   |      13.356 |       -9.603 |     17.696 |     -13.088 |      163 |
| Resort Hotel |      21.276 |      -21.141 |     24.698 |     -22.619 |      166 |

*Expected cancelled rooms per hotel-night (sum of calibrated probabilities) vs actual; low bias means the probabilities add up for the overbooking plan.*

### 13. Hand-off
- `data/processed/predictions.parquet` → overbooking/channel plan and the app (booking_id, split, p_raw, p_cal, risk_band, action, reason_1..3, p_lite, in_sample).
- Thresholds (t_medium, t_high) in `cancel_model_meta.json` → the app.
- `cancel_model_lite.joblib` → the app's booking-log upload path.

### 14. Figures
- `outputs/figures/model_01_leakage_audit.png`
- `outputs/figures/model_02_roc_pr.png`
- `outputs/figures/model_03_calibration.png`
- `outputs/figures/model_04_auc_vs_value.png`
- `outputs/figures/model_05_value_sensitivity.png`
- `outputs/figures/model_06_threshold_curve.png`
- `outputs/figures/model_07_shap_importance.png`
- `outputs/figures/model_08_shap_beeswarm.png`
- `outputs/figures/model_09_risk_bands.png`
- `outputs/figures/model_10_lite_vs_full.png`
- `outputs/figures/model_11_nightly_check.png`
- `outputs/figures/model_12_imbalance.png`

### 15. Deviations and Notes
- Tree preprocessors emit numpy arrays so LightGBM does not choke on one-hot feature names that contain spaces/slashes.
- Arrival dates are correct (1 Jul 2015 is a Wednesday); the source simply counts the Sunday/Monday nights of the recorded dates as weekend nights, which we keep only for dataset lite features. Template inputs use the Bangladesh weekend (Thursday/Friday nights, `lite.template_weekend_nights`).
- **Resort calibration gap (test period).** On the Resort Hotel test months the model under-predicts cancellations: predicted cancel rate 27.5% vs actual 35.1%, and expected cancelled rooms per night run about 21 below actual (MAE 21 rooms). Calibration was fitted on the winter validation months (Jan–Mar), which cancel less than the Jun–Aug test peak, so probabilities are low for the test season. A later stage will shift the probabilities to each month's forecast cancellation rate before the overbooking plan uses them.

<!-- /stage:model -->

<!-- stage:forecast -->
## Forecast Stage — 2026-12-26T19:01:39+00:00  git f3a11a1

### 1. Run info
- UTC: 2026-12-26T19:01:39+00:00 · git f3a11a1 · Python 3.12.3 · statsmodels 0.15.0
- Timing per step: see the terminal `[step i/N]` lines (tee'd to outputs/logs/).

### 2. On the books
Rooms *on the books* at lead L for a night n = bookings covering n made by n−L and not cancelled by n−L. `reservation_status_date` is banned as a model feature but is used correctly here to reconstruct what the hotel knew on each past day. `otb_0 == final` (stayed rooms) is asserted for every hotel-night.
| hotel        |   mean_final |   otb_7 |   otb_14 |   otb_30 |   otb_60 |   otb_90 |
|:-------------|-------------:|--------:|---------:|---------:|---------:|---------:|
| City Hotel   |        171.8 |   162.4 |    156.3 |    143.2 |    119.7 |     97.1 |
| Resort Hotel |        150.7 |   138.2 |    132.7 |    124.3 |    107.4 |     94.5 |

### 3. Booking curves
Share of final rooms already on the books rises as the night approaches; the resort fills earlier (longer lead times) than the city. See `fc_booking_curve.csv` and `fc_01_booking_curves.png`.

### 4. Booking-method results (selected on valid, scored on test)
**Selected method per hotel × lead (lowest valid MAE):**
| hotel        |   lead | method            |   valid_mae |
|:-------------|-------:|:------------------|------------:|
| City Hotel   |      7 | additive_pickup   |        7.78 |
| City Hotel   |     14 | pickup_regression |       12.18 |
| City Hotel   |     30 | pickup_regression |       17.9  |
| City Hotel   |     60 | pickup_regression |       21.05 |
| City Hotel   |     90 | pickup_regression |       24.47 |
| Resort Hotel |      7 | pickup_regression |        8.74 |
| Resort Hotel |     14 | pickup_regression |       13.32 |
| Resort Hotel |     30 | pickup_regression |       16.06 |
| Resort Hotel |     60 | additive_pickup   |       17.3  |
| Resort Hotel |     90 | pickup_regression |       21.5  |

**Test MAE per method (rooms/night):**
| hotel        |   lead |   additive_pickup |   multiplicative_pickup |   otb_only |   pickup_regression |   seasonal_naive |   seasonal_pickup |
|:-------------|-------:|------------------:|------------------------:|-----------:|--------------------:|-----------------:|------------------:|
| City Hotel   |      7 |               4.5 |                     4.6 |        7   |                 3.9 |             14.1 |               7.2 |
| City Hotel   |     14 |               5.8 |                     6   |        9.1 |                 4.8 |             14.1 |               8.3 |
| City Hotel   |     30 |               9.5 |                     9.8 |       16.1 |                 7.5 |             14.1 |              11.7 |
| City Hotel   |     60 |               9.1 |                     9.5 |       28.9 |                 8.2 |             14.1 |              17.2 |
| City Hotel   |     90 |               9   |                     9.4 |       49.1 |                 8.7 |             14.1 |              15.2 |
| Resort Hotel |      7 |               4.2 |                     4.5 |        7.9 |                 3.7 |              8   |               4.9 |
| Resort Hotel |     14 |               5.4 |                     6   |       11.4 |                 4.2 |              8   |               5.9 |
| Resort Hotel |     30 |               8.2 |                     9.2 |       17.4 |                 5.5 |              8   |               8.7 |
| Resort Hotel |     60 |              10   |                    10.3 |       25.4 |                 6   |              8   |              12.4 |
| Resort Hotel |     90 |               8.3 |                    10.1 |       35.1 |                 6.1 |              8   |              11.7 |

*Trust `pickup_regression` at every lead; `seasonal_naive` is a lead-independent reference; `additive`/`multiplicative_pickup` are good only at short leads.*

### 5. Time-series results
| hotel        | method          |   mae |   rmse |   bias |   fit_seconds |
|:-------------|:----------------|------:|-------:|-------:|--------------:|
| City Hotel   | holt_winters    | 10.99 |  12.81 |  -8.65 |          0.14 |
| City Hotel   | prophet         | 13.18 |  16.56 |   1.19 |          0.08 |
| City Hotel   | sarimax_fourier | 82.23 |  92.56 | -82.05 |          0.63 |
| City Hotel   | seasonal_naive  | 14.16 |  21.56 | -10.48 |          0    |
| Resort Hotel | holt_winters    | 12.58 |  14.29 |  -8.49 |          0.1  |
| Resort Hotel | prophet         | 28.5  |  30.47 |  28.37 |          0.08 |
| Resort Hotel | sarimax_fourier | 22.52 |  24.79 |  22.38 |          1.8  |
| Resort Hotel | seasonal_naive  |  7.99 |  12.41 |  -0.92 |          0    |

*Holt-Winters is the steadiest; SARIMAX and Prophet are unstable with under two years of history (short-history caveat).*

### 6. Monthly cancellation-rate forecast
| method         |   horizon | period   | in_sample   |      mae |   n |
|:---------------|----------:|:---------|:------------|---------:|----:|
| model_mean     |         1 | train    | True        | nan      |   0 |
| model_mean     |         1 | valid    | True        | nan      |   0 |
| model_mean     |         1 | test     | False       |   0.0489 |  10 |
| model_mean     |         3 | train    | True        | nan      |   0 |
| model_mean     |         3 | valid    | True        | nan      |   0 |
| model_mean     |         3 | test     | False       |   0.0489 |  10 |
| last_month     |         1 | train    | False       |   0.0358 |   8 |
| last_month     |         1 | valid    | False       |   0.0413 |   6 |
| last_month     |         1 | test     | False       |   0.038  |  10 |
| last_month     |         3 | train    | False       |   0.0642 |   8 |
| last_month     |         3 | valid    | False       |   0.0542 |   6 |
| last_month     |         3 | test     | False       |   0.0971 |  10 |
| seasonal_naive |         1 | train    | False       |   0.0554 |   8 |
| seasonal_naive |         1 | valid    | False       |   0.0401 |   6 |
| seasonal_naive |         1 | test     | False       |   0.05   |  10 |
| seasonal_naive |         3 | train    | False       |   0.0554 |   8 |
| seasonal_naive |         3 | valid    | False       |   0.0401 |   6 |
| seasonal_naive |         3 | test     | False       |   0.05   |  10 |
| seasonal_trend |         1 | train    | False       |   0.112  |   8 |
| seasonal_trend |         1 | valid    | False       |   0.054  |   6 |
| seasonal_trend |         1 | test     | False       |   0.0343 |  10 |
| seasonal_trend |         3 | train    | False       |   0.2332 |   6 |
| seasonal_trend |         3 | valid    | False       |   0.0673 |   6 |
| seasonal_trend |         3 | test     | False       |   0.0439 |  10 |

### 7. Recalibration
**Target method chosen honestly on non-test origins only: `last_month`.** The earlier `seasonal_trend` choice was informed by the test months (it was scored there), so it was test-leaking; on the pre-test origins it is in fact the worst of the three candidates. `seasonal_trend` is kept below only as a reported sensitivity row (`target_method` column); `model_mean` is excluded from the choice because its train/valid months are in-sample.

| target_method   |   weight | hotel        |   nightly_mae |   nightly_bias |   brier |   auc |
|:----------------|---------:|:-------------|--------------:|---------------:|--------:|------:|
| last_month      |      0   | City Hotel   |         13.36 |          -9.6  |    0.16 |  0.83 |
| last_month      |      0   | Resort Hotel |         21.28 |         -21.14 |    0.16 |  0.85 |
| last_month      |      0.5 | City Hotel   |         15.02 |          -5.17 |    0.16 |  0.83 |
| last_month      |      0.5 | Resort Hotel |         14.97 |         -14.17 |    0.15 |  0.85 |
| last_month      |      1   | City Hotel   |         21.78 |          -0.78 |    0.17 |  0.82 |
| last_month      |      1   | Resort Hotel |         10.58 |          -7.24 |    0.15 |  0.84 |
| seasonal_trend  |      0   | City Hotel   |         13.36 |          -9.6  |    0.16 |  0.83 |
| seasonal_trend  |      0   | Resort Hotel |         21.28 |         -21.14 |    0.16 |  0.85 |
| seasonal_trend  |      0.5 | City Hotel   |         14.4  |          -5.26 |    0.16 |  0.83 |
| seasonal_trend  |      0.5 | Resort Hotel |         12.6  |         -11.82 |    0.15 |  0.84 |
| seasonal_trend  |      1   | City Hotel   |         18.82 |          -0.95 |    0.17 |  0.83 |
| seasonal_trend  |      1   | Resort Hotel |         10.3  |          -2.53 |    0.15 |  0.84 |

*With the honestly chosen method (`last_month`) the conclusion still holds: shifting each month's probabilities to the forecast rate helps where the seasonal swing is large (the resort: nightly MAE and bias drop) and adds noise where the model was already calibrated (the city, which gets worse). The default weight is 1.0; the channel plan decides per hotel later.*

### 8. Weekly demand and forward forecast
- `fc_weekly_demand.csv`: 46 hotel-weeks of forecast vs actual room-nights at the planning lead (the channel plan's input).
- Forward 13-week forecast uses **prophet** (best test MAE among interval methods); on-the-books methods cannot be used beyond the data end.

### 9. Hand-off
- `fc_weekly_demand.csv` and `fc_forward_forecast.csv` → channel plan and app.
- `predictions_seasonal.parquet` → overbooking.
- `fc_cancel_rate_forecasts.csv` → the app's 'next months' view.

### 10. Figures
- `outputs/figures/fc_01_booking_curves.png`
- `outputs/figures/fc_02_error_by_lead.png`
- `outputs/figures/fc_03_resort_test_forecast.png`
- `outputs/figures/fc_04_ts_models.png`
- `outputs/figures/fc_05_cancel_rate_monthly.png`
- `outputs/figures/fc_06_recalibration_nightly.png`
- `outputs/figures/fc_07_weekly_demand.png`
- `outputs/figures/fc_08_forward_forecast.png`

### 11. Deviations and notes
- `additive_pickup` at long leads (about 9–10 rooms) is far better than the CLAUDE.md prototype figure (which expected it to be worse than `otb_only` beyond 30 days). An independent loop re-computation confirms our value (resort lead 60: 9.96 vs 10.0), so the prototype figure was wrong, not the pipeline.
- `pickup_regression` likewise stays accurate at long leads (it leans on last-year final), so City lead-90 MAE is far below the prototype's 23; `multiplicative_pickup` is kept bounded by the capacity clip rather than exploding.
- SARIMAX is unstable with under two years of daily history: its resort test MAE differs across machines (22.5 on one, 17.0 on another), which is further evidence of the short-history problem; Prophet also warns its yearly seasonality is weakly identified.

<!-- /stage:forecast -->

<!-- stage:policy -->
## Policy Stage — 2026-12-27T18:57:42+00:00  git 264d26e

### 1. Run info
- UTC 2026-12-27T18:57:42+00:00 · git 264d26e · Python 3.12.3
- Timing per step: see the terminal `[step i/N]` lines (tee'd to outputs/logs/).

### 2. Channel study
**Question:** do bookings made *directly* cancel less than *online-agent* bookings once we account for who books direct? Covariates: booking-time traits (lead time, nights, weekend share, ADR, party, history, hotel, month, year, meal, room type, customer type). Excluded on purpose: anything the channel can cause or that is recorded after booking (special requests, parking, booking changes, waiting list, assigned room, agent/company/country, distribution channel, deposit type).
|     n |   n_treated |   n_control |   raw_direct_rate |   raw_agent_rate |   raw_diff_pts |   ps_median_treated |   ps_median_control |   treated_outside_overlap |
|------:|------------:|------------:|------------------:|-----------------:|---------------:|--------------------:|--------------------:|--------------------------:|
| 63285 |       11764 |       51521 |             0.147 |            0.354 |        -20.662 |               0.281 |               0.118 |                     0.002 |

### 3. Balance and overlap
- Max |SMD| 0.67 before → 0.035 after matching; propensity medians treated 0.28 vs control 0.12; 0.2% of treated outside the overlap.

### 4. Effects
| method      | scope        |   estimate |       lo |       hi |     n |
|:------------|:-------------|-----------:|---------:|---------:|------:|
| raw_diff    | overall      |    -0.2066 | nan      | nan      | 63285 |
| matched_att | overall      |    -0.0873 |  -0.0965 |  -0.0784 | 11748 |
| ipw_att     | overall      |    -0.0829 |  -0.0902 |  -0.0736 | 63285 |
| aipw_ate    | overall      |    -0.145  |  -0.1568 |  -0.1344 | 63285 |
| matched_att | City Hotel   |    -0.1043 |  -0.1187 |  -0.0903 |  5525 |
| matched_att | Resort Hotel |    -0.0723 |  -0.0848 |  -0.0605 |  6223 |

*About 12 of the 21-point raw gap is explained by who books direct; the remaining 9 points is the estimated channel effect. Matching/IPW estimate the effect for the kind of guests who book direct (ATT); AIPW estimates it for everyone (ATE), which is larger because the two groups differ.*

*DoWhy's linear-regression estimate (-11.4 points) averages over all bookings, so it sits between the effect for direct bookers (ATT, -8.7) and for everyone (ATE, -14.5).*

### 5. Robustness
| refuter                   |   new_effect |   p_value |   estimate |       lo |      hi |
|:--------------------------|-------------:|----------:|-----------:|---------:|--------:|
| estimate                  |      -0.1135 |  nan      |    -0.1135 | nan      | nan     |
| placebo_treatment_refuter |      -0.0025 |    0.4385 |    -0.1135 | nan      | nan     |
| random_common_cause       |      -0.1136 |    0.4428 |    -0.1135 | nan      | nan     |
| data_subset_refuter       |      -0.1144 |    0.419  |    -0.1135 | nan      | nan     |
| manual_placebo_ipw        |       0.0015 |  nan      |    -0.1135 |  -0.0075 |   0.008 |

*Both placebo checks pass: the DoWhy placebo (linear-regression estimator) is -0.002 (passes, ≈ 0); our permutation placebo on the IPW ATT is +0.001 (95% range -0.007 to +0.008; passes, ≈ 0). A placebo (fake) treatment should show no effect, and these do.*

*E-value 2.57: an unmeasured factor would need to be associated with both channel and cancellation by a risk ratio of about 2.6 to explain the effect away.*

### 6. Money view
- Moving one booking from an online agent to direct is worth about €98.2 per booking (21.2% of the booking's value €464) — the most a direct-booking perk can cost per booking moved. Assumes commissions Online TA 0.18 / Direct 0.00 and resale share 0.3.

### 7. Deposits: what the data cannot tell us
| comparison         | treatment   |   n_treated |   n_control |   n_total_raw |   n_after_dedup |   raw_diff |   matched_att |     lo |     hi | known_artifact   | decision_grade   | label              |
|:-------------------|:------------|------------:|------------:|--------------:|----------------:|-----------:|--------------:|-------:|-------:|:-----------------|:-----------------|:-------------------|
| refundable_vs_none | Refundable  |         107 |       86084 |           162 |             107 |    -0.0242 |        0.1589 | 0.0699 | 0.2386 | False            | False            | not decision-grade |
| nonrefund_vs_none  | Non Refund  |        1037 |       86084 |         14586 |            1037 |     0.6798 |        0.498  | 0.4671 | 0.5304 | True             | False            | recording artifact |

*After removing the Non-Refund recording artifact only a handful of Refundable bookings remain (mostly resort groups), so the Refundable vs No-Deposit estimate has a very wide CI and is **not decision-grade**. De-duplication leaves 1,037 of 14,586 Non-Refund bookings (93% are duplicates), so the Non-Refund comparison is a **recording artifact** and is never decision-grade, whatever its size; matching on observed covariates cannot remove it. The deposit question needs a field experiment.*

### 8. Test plan
*Weeks use the binding constraint — `max(n_primary, n_guardrail) × 2 ÷ weekly volume` — so a demanding guardrail can set the duration.*
| test            | unit            | population            | primary                   | guardrail                                                                        | direction   |   baseline |   relative_effect |   target_rate |   n_per_arm |   n_guardrail | binding   |   weeks_184 |   weeks_100 |   money_per_week_eur |
|:----------------|:----------------|:----------------------|:--------------------------|:---------------------------------------------------------------------------------|:------------|-----------:|------------------:|--------------:|------------:|--------------:|:----------|------------:|------------:|---------------------:|
| reconfirmation  | booking         | risk band medium+high | is_canceled               | complaints or opt-outs per 1,000 messages (track, no power target)               | decrease    |     0.6916 |              0.05 |        0.6571 |        2881 |           nan | primary   |        41.7 |        76.7 |                 2267 |
| reconfirmation  | booking         | risk band medium+high | is_canceled               | complaints or opt-outs per 1,000 messages (track, no power target)               | decrease    |     0.6916 |              0.1  |        0.6225 |         738 |           nan | primary   |        10.7 |        19.6 |                 4534 |
| reconfirmation  | booking         | risk band medium+high | is_canceled               | complaints or opt-outs per 1,000 messages (track, no power target)               | decrease    |     0.6916 |              0.15 |        0.5879 |         335 |           nan | primary   |         4.8 |         8.9 |                 6800 |
| advance_request | booking         | risk band high        | is_canceled               | booking completion rate (non-inferiority margin 3 points, ASSUMED baseline 0.95) | decrease    |     0.7262 |              0.1  |        0.6535 |         635 |           653 | guardrail |        11.6 |        21.3 |                 3890 |
| advance_request | booking         | risk band high        | is_canceled               | booking completion rate (non-inferiority margin 3 points, ASSUMED baseline 0.95) | decrease    |     0.7262 |              0.2  |        0.5809 |         167 |           653 | guardrail |        11.6 |        21.3 |                 7779 |
| advance_request | booking         | risk band high        | is_canceled               | booking completion rate (non-inferiority margin 3 points, ASSUMED baseline 0.95) | decrease    |     0.7262 |              0.3  |        0.5083 |          77 |           653 | guardrail |        11.6 |        21.3 |                11669 |
| direct_perk     | website visitor | all website visitors  | direct booking conversion | average booking value (must not fall)                                            | increase    |     0.02   |              0.1  |        0.022  |       80638 |           nan | primary   |        80.6 |       148.4 |                  393 |
| direct_perk     | website visitor | all website visitors  | direct booking conversion | average booking value (must not fall)                                            | increase    |     0.02   |              0.2  |        0.024  |       21067 |           nan | primary   |        21.1 |        38.8 |                  786 |
| direct_perk     | website visitor | all website visitors  | direct booking conversion | average booking value (must not fall)                                            | increase    |     0.02   |              0.3  |        0.026  |        9758 |           nan | primary   |         9.8 |        18   |                 1179 |

- Advance-request guardrail (non-inferiority, completion baseline 0.95, margin 0.03): 653 per arm.

- **Reconfirmation** is the most realistic — a large eligible population (risk band medium+high) reaches 80% power in about 5 weeks at its 15% effect; **advance-request** runs on the high-risk band only and is guardrail-bound (about 12 weeks at 10%), so the completion guardrail, not the primary metric, often sets its length; **direct-perk** needs instrumented website traffic and about 10 weeks at 30%.

### 9. Simulation evidence
**Power curve (reconfirmation, design effect):**
|   n_per_arm |   multiplier |   power_plain |   power_adjusted |
|------------:|-------------:|--------------:|-----------------:|
|         443 |          0.6 |         0.58  |            0.634 |
|         517 |          0.7 |         0.645 |            0.684 |
|         590 |          0.8 |         0.675 |            0.718 |
|         664 |          0.9 |         0.742 |            0.771 |
|         738 |          1   |         0.802 |            0.843 |
|         886 |          1.2 |         0.875 |            0.901 |

**Peeking (A/A false positives):**
|   looks |   false_positive_rate |
|--------:|----------------------:|
|       1 |                 0.05  |
|       5 |                 0.166 |
|      10 |                 0.201 |
|      30 |                 0.289 |

**One simulated experiment at the designed n:**
| analysis   |   control_rate |   treatment_rate |   effect |      lo |      hi |   p_value | adjusted   |
|:-----------|---------------:|-----------------:|---------:|--------:|--------:|----------:|:-----------|
| plain      |         0.6965 |           0.6179 |  -0.0786 | -0.1269 | -0.0303 |    0.0015 | False      |
| adjusted   |         0.6965 |           0.6179 |  -0.0802 | -0.1274 | -0.0331 |    0.0009 | True       |

*Using the cancellation risk score as a covariate raises power at the same n (fewer bookings for 80% power); peeking every day inflates the false-positive rate well above 5%.*

### 10. Hand-off
- The channel effect and its money value go to the channel plan and the marketing plan.
- The test plan goes to the report and the app's 'experiments' page.

### 11. Figures
- `outputs/figures/pol_01_channel_effects.png`
- `outputs/figures/pol_02_balance.png`
- `outputs/figures/pol_03_propensity_overlap.png`
- `outputs/figures/pol_04_refutation.png`
- `outputs/figures/pol_05_power_curves.png`
- `outputs/figures/pol_06_test_durations.png`
- `outputs/figures/pol_07_peeking.png`
- `outputs/figures/pol_08_simulated_experiment.png`
- `outputs/figures/pol_09_deposit_evidence.png`

### 12. Deviations and notes
- Resort test weekly volume (~402 bookings/week overall) runs above the prototype's 354; the durations are correspondingly a little shorter. The shares, baselines and sample sizes match.
- IPW ATT (−8.3 pts) is slightly larger than the prototype's −7.8; same conclusion.
- DoWhy's `placebo_treatment_refuter` returns about +0.14 with `backdoor.propensity_score_weighting` even with `placebo_type="permute"` (a known artifact of how that estimator reuses the fitted weights), which is not a real placebo failure. We therefore run the refuters with `backdoor.linear_regression` (placebo ≈ +0.008) and add our own permutation placebo on the IPW ATT (≈ 0); both agree the estimate is not an artifact.

<!-- /stage:policy -->

<!-- stage:pricing -->
## Pricing Stage — 2026-12-27T18:57:45+00:00  git 264d26e

### 1. Run info
- UTC 2026-12-27T18:57:45+00:00 · git 264d26e · Python 3.12.3
- Sample: 84,548 bookings (de-duplicated, no Non-Refund, ADR > 0, nights >= 1).
- Timing per step: see the terminal `[step i/N]` lines (tee'd to outputs/logs/).

### 2. Why naive elasticity is wrong
| name            |   elasticity |    se |    lo |    hi |   n |
|:----------------|-------------:|------:|------:|------:|----:|
| pooled          |        0.89  | 0.071 | 0.752 | 1.029 | 228 |
| month_fe        |        1.173 | 0.252 | 0.679 | 1.668 | 228 |
| week_of_year_fe |        1.946 | 0.586 | 0.798 | 3.095 | 228 |

*Regressing weekly room-nights on weekly price gives a **positive** slope (pooled +0.89), and adding month or week-of-year fixed effects makes it more positive, not less. Hotels raise prices when demand is high, so a naive regression measures demand driving price, not price driving demand.*

### 3. Within-week room-type elasticity
| scope                   | hotel        | season   |   elasticity |    se |     lo |     hi |   n_cells |   n_weeks |
|:------------------------|:-------------|:---------|-------------:|------:|-------:|-------:|----------:|----------:|
| overall                 | nan          | nan      |       -0.09  | 0.179 | -0.443 |  0.264 |       927 |       114 |
| City Hotel              | City Hotel   | nan      |        0.819 | 0.381 |  0.064 |  1.574 |       409 |       114 |
| Resort Hotel            | Resort Hotel | nan      |       -0.635 | 0.162 | -0.956 | -0.315 |       518 |       114 |
| City Hotel / off        | City Hotel   | off      |        0.799 | 0.568 | -0.348 |  1.946 |       140 |        43 |
| City Hotel / peak       | City Hotel   | peak     |        0.89  | 0.687 | -0.501 |  2.281 |       166 |        44 |
| City Hotel / shoulder   | City Hotel   | shoulder |        0.435 | 0.565 | -0.727 |  1.596 |       103 |        27 |
| Resort Hotel / off      | Resort Hotel | off      |       -0.738 | 0.478 | -1.703 |  0.227 |       154 |        43 |
| Resort Hotel / peak     | Resort Hotel | peak     |       -0.094 | 0.2   | -0.497 |  0.31  |       242 |        44 |
| Resort Hotel / shoulder | Resort Hotel | shoulder |       -0.186 | 0.314 | -0.832 |  0.46  |       122 |        27 |

*Comparing room types in the **same hotel and week** (two-way fixed effects: hotel x week and hotel x room type), the Resort elasticity is -0.64 and every Resort season is negative. This measures how bookings shift **between room types** when one is priced higher relative to the others. That substitution is an **upper bound** on what a hotel-wide discount could do, because guests switch room types far more easily than they decide to come at all.*

*The City elasticity is +0.82 (positive): even within room types, City prices still follow demand, so the City panel is **not identified**.*

*We do not estimate a panel by the Part-2 guest segments: segment membership was defined partly by ADR, so a segment's price and size are linked by construction and the elasticity would be mechanical, not behavioural.*

### 4. Robustness
| check             | hotel        |   param |   elasticity |    se |     lo |     hi |   n_cells |   n_weeks |
|:------------------|:-------------|--------:|-------------:|------:|-------:|-------:|----------:|----------:|
| min_cell          | Resort Hotel |       5 |       -0.463 | 0.203 | -0.866 | -0.061 |       660 |       114 |
| min_cell          | Resort Hotel |      10 |       -0.635 | 0.162 | -0.956 | -0.315 |       518 |       114 |
| min_cell          | Resort Hotel |      20 |       -0.966 | 0.223 | -1.408 | -0.524 |       366 |       114 |
| placebo_next_week | Resort Hotel |     nan |       -0.689 | 0.188 | -1.061 | -0.317 |       465 |       113 |
| market_segment    | Resort Hotel |     nan |       -0.093 | 0.289 | -0.666 |  0.48  |       466 |       114 |
| min_cell          | City Hotel   |       5 |        0.678 | 0.357 | -0.03  |  1.385 |       517 |       114 |
| min_cell          | City Hotel   |      10 |        0.819 | 0.381 |  0.064 |  1.574 |       409 |       114 |
| min_cell          | City Hotel   |      20 |        1.537 | 0.57  |  0.407 |  2.667 |       285 |       114 |
| placebo_next_week | City Hotel   |     nan |        1.06  | 0.449 |  0.171 |  1.949 |       363 |       113 |
| market_segment    | City Hotel   |     nan |        0.369 | 0.359 | -0.343 |  1.08  |       503 |       114 |
| market_segment    | overall      |     nan |        0.102 | 0.221 | -0.333 |  0.538 |       969 |       114 |

*The Resort estimate is fragile: it moves from about -0.46 to -0.97 as the minimum cell size rises (5 -> 10 -> 20). The next-week-price **placebo is -0.69, not ~0** — leftover room-type trends leak in, so the within-week estimate is **not clean**. The market-segment panel is +0.10 (CI includes 0), still reflecting prices following demand. Reported plainly: these checks mean we cannot pin the elasticity down precisely.*

### 5. Price and cancellation
- Paying 10% above the going rate for the **same stay** (same hotel x week x room type) raises cancellation by about +0.3 points (coefficient 0.032, SE 0.008). Small, but it supports **rate parity / price matching**: do not let a guest pay well above the going rate, as it slightly raises the chance they cancel.

### 6. Economics
**Break-even elasticity** (a discount must be more elastic than this to raise profit):
|   discount |   cost_share |   break_even |
|-----------:|-------------:|-------------:|
|        0.1 |         0.2  |       -1.267 |
|        0.2 |         0.2  |       -1.289 |
|        0.3 |         0.2  |       -1.318 |
|        0.1 |         0.25 |       -1.358 |
|        0.2 |         0.25 |       -1.39  |
|        0.3 |         0.25 |       -1.432 |
|        0.1 |         0.3  |       -1.463 |
|        0.2 |         0.3  |       -1.508 |
|        0.3 |         0.3  |       -1.569 |

**Capacity slack** (weekly occupancy per hotel x season):
| hotel        | season   |   median_occupancy |   p90_occupancy |   share_weeks_at_cap | binds   |
|:-------------|:---------|-------------------:|----------------:|---------------------:|:--------|
| City Hotel   | off      |              0.645 |           0.901 |                0.116 | False   |
| City Hotel   | peak     |              0.944 |           0.982 |                0.643 | True    |
| City Hotel   | shoulder |              0.905 |           0.968 |                0.519 | True    |
| Resort Hotel | off      |              0.611 |           0.858 |                0.023 | False   |
| Resort Hotel | peak     |              0.977 |           0.987 |                1     | True    |
| Resort Hotel | shoulder |              0.929 |           0.965 |                0.667 | True    |

**Discount scenarios, Resort** (profit change vs no discount; at the estimate and at an elastic -1.5):
| hotel        | season   |   discount | elasticity_label   |   elasticity |   room_nights_after | at_capacity   |   revenue_change_pct |   profit_change_pct |
|:-------------|:---------|-----------:|:-------------------|-------------:|--------------------:|:--------------|---------------------:|--------------------:|
| Resort Hotel | off      |        0.1 | estimate           |        -0.09 |             852.721 | False         |               -0.091 |              -0.125 |
| Resort Hotel | off      |        0.1 | e=-1.5             |        -1.5  |             989.341 | False         |                0.054 |               0.015 |
| Resort Hotel | off      |        0.2 | estimate           |        -0.09 |             861.762 | False         |               -0.184 |              -0.252 |
| Resort Hotel | off      |        0.2 | e=-1.5             |        -1.5  |            1180.52  | False         |                0.118 |               0.025 |
| Resort Hotel | off      |        0.3 | estimate           |        -0.09 |             872.127 | False         |               -0.277 |              -0.381 |
| Resort Hotel | off      |        0.3 | e=-1.5             |        -1.5  |            1288     | True          |                0.067 |              -0.085 |
| Resort Hotel | peak     |        0.1 | estimate           |        -0.09 |            1288     | True          |               -0.298 |              -0.324 |
| Resort Hotel | peak     |        0.1 | e=-1.5             |        -1.5  |            1288     | True          |               -0.298 |              -0.324 |
| Resort Hotel | peak     |        0.2 | estimate           |        -0.09 |            1288     | True          |               -0.376 |              -0.428 |
| Resort Hotel | peak     |        0.2 | e=-1.5             |        -1.5  |            1288     | True          |               -0.376 |              -0.428 |
| Resort Hotel | peak     |        0.3 | estimate           |        -0.09 |            1288     | True          |               -0.454 |              -0.532 |
| Resort Hotel | peak     |        0.3 | e=-1.5             |        -1.5  |            1288     | True          |               -0.454 |              -0.532 |
| Resort Hotel | shoulder |        0.1 | estimate           |        -0.09 |            1288     | True          |               -0.14  |              -0.172 |
| Resort Hotel | shoulder |        0.1 | e=-1.5             |        -1.5  |            1288     | True          |               -0.14  |              -0.172 |
| Resort Hotel | shoulder |        0.2 | estimate           |        -0.09 |            1288     | True          |               -0.236 |              -0.299 |
| Resort Hotel | shoulder |        0.2 | e=-1.5             |        -1.5  |            1288     | True          |               -0.236 |              -0.299 |
| Resort Hotel | shoulder |        0.3 | estimate           |        -0.09 |            1288     | True          |               -0.331 |              -0.427 |
| Resort Hotel | shoulder |        0.3 | e=-1.5             |        -1.5  |            1288     | True          |               -0.331 |              -0.427 |

**Package vs discount** (profit per baseline room-night, in units of ADR):
| option    |   demand_multiplier |   profit_per_rn |   elasticity |
|:----------|--------------------:|----------------:|-------------:|
| no_action |              1      |          0.75   |      -0.0895 |
| discount  |              1.0095 |          0.6562 |      -0.0895 |
| package   |              1.0095 |          0.7167 |      -0.0895 |
| no_action |              1      |          0.75   |      -1.5    |
| discount  |              1.1712 |          0.7613 |      -1.5    |
| package   |              1.1712 |          0.8316 |      -1.5    |

### 7. Pricing rules
| hotel        | season   |   elasticity |     lo |    hi | binds   | rule                                                                          | reason                                                                                               |
|:-------------|:---------|-------------:|-------:|------:|:--------|:------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------|
| City Hotel   | off      |        0.799 | -0.348 | 1.946 | False   | No evidence a discount fills rooms; use packages; test with an A/B test first | the within-week elasticity is not identified (>= 0 or not estimable)                                 |
| City Hotel   | peak     |        0.89  | -0.501 | 2.281 | True    | Hold price: no spare rooms; never discount                                    | median weekly occupancy 94% is at or above the binding threshold; a discount cannot sell extra rooms |
| City Hotel   | shoulder |        0.435 | -0.727 | 1.596 | True    | Hold price: no spare rooms; never discount                                    | median weekly occupancy 90% is at or above the binding threshold; a discount cannot sell extra rooms |
| Resort Hotel | off      |       -0.738 | -1.703 | 0.227 | False   | A discount up to 30% can pay; test it first                                   | the CI lower bound (-1.70) is beyond the break-even elasticity (-1.43) for a 30% cut                 |
| Resort Hotel | peak     |       -0.094 | -0.497 | 0.31  | True    | Hold price: no spare rooms; never discount                                    | median weekly occupancy 98% is at or above the binding threshold; a discount cannot sell extra rooms |
| Resort Hotel | shoulder |       -0.186 | -0.832 | 0.46  | True    | Hold price: no spare rooms; never discount                                    | median weekly occupancy 93% is at or above the binding threshold; a discount cannot sell extra rooms |

*Plain reading: the Resort elasticity cannot be pinned down (robustness moves it, the placebo fails), **but the decision does not need the exact value**. A discount only pays if elasticity is beyond about -1.36; the Resort point estimate (-0.64) sits well on the safe side, so room-rate discounts are very unlikely to raise profit. Value-add packages give the guest the same perceived value at about 40% of the cost, and in capacity-binding weeks a discount cannot sell extra rooms at all.*

### 8. Hand-off
- The pricing rules and package economics go to the marketing plan and the app.
- Capacity slack (which hotel x season has spare rooms) goes to the channel plan.

### 9. Figures
- `outputs/figures/pr_01_price_follows_demand.png`
- `outputs/figures/pr_02_elasticity_estimates.png`
- `outputs/figures/pr_03_robustness.png`
- `outputs/figures/pr_04_break_even.png`
- `outputs/figures/pr_05_discount_scenarios.png`
- `outputs/figures/pr_06_capacity_slack.png`
- `outputs/figures/pr_07_package_vs_discount.png`
- `outputs/figures/pr_08_price_cancel.png`

### 10. Deviations and notes
- Next-week placebo (-0.69) is more negative than the prototype's -0.37; the conclusion (a failed placebo, so an unclean estimate) is the same and is reported plainly rather than forced.
- Market-segment panel (overall +0.10) is near the prototype's +0.15; both are small and not identified.
- Resort off-season is the one cell whose wide-CI elastic tail crosses break-even, so its rule says 'a discount can pay; test it first'; the point estimates stay on the safe side.

<!-- /stage:pricing -->
