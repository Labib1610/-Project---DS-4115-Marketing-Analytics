<!-- stage:prepare -->
## Prepare Stage — 2026-12-22T14:29:56Z  git 2e87e6c

### 1. Run Info
- UTC: 2026-12-22T14:29:56Z
- Git: 2e87e6c
- Python: 3.12.3
- pandas 3.1.2 · numpy 2.5.5 · scikit-learn 1.10.0 · matplotlib 3.11.2 · seaborn 0.13.2

**Timing (seconds):**
- 1_download: 0.02
- 1_validate: 0.05
- 2_clean: 0.17
- 2_features: 0.12
- 3_occupancy: 0.14
- 4_kpis: 0.04
- 5_cancel_outlier: 0.21
- 6_figures: 2.77
- 7_features_preprocessor: 0.88
- **Total**: 4.40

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

### 12. Deviations and Notes
None

<!-- /stage:prepare -->
