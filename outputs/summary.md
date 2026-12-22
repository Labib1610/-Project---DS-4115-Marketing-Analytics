<!-- stage:prepare -->
## Prepare Stage — 2026-12-22T14:12:27Z  git 769b4d3

### 1. Run Info
- UTC: 2026-12-22T14:12:27Z
- Git: 769b4d3
- Python: 3.12.3
- pandas 3.1.2 · numpy 2.5.5 · scikit-learn 1.10.0 · matplotlib 3.11.2 · seaborn 0.13.2

**Timing (seconds):**
- 1_download: 0.02
- 1_validate: 0.05
- 2_clean: 0.21
- 2_features: 0.11
- 3_occupancy: 0.22
- 4_kpis: 0.02
- 5_cancel_outlier: 0.19
- 6_figures: 2.86
- 7_features_preprocessor: 0.90
- **Total**: 4.58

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
| kpi                           |    Resort Hotel |      City Hotel |
|:------------------------------|----------------:|----------------:|
| Bookings                      | 18564           | 38058           |
| Cancellations                 |  4928           | 15395           |
| Cancellation rate             |     0.26546     |     0.404514    |
| Room-nights lost              | 22222           | 47145           |
| Revenue lost                  |     2.26965e+06 |     4.92205e+06 |
| Revenue realized              |     4.81109e+06 |     6.85561e+06 |
| Room-nights realized          | 53966           | 65424           |
| ADR realized                  |    89.1505      |   104.787       |
| Avg lead time (days)          |    92.1411      |   108.207       |
| Direct share                  |     0.158479    |     0.071155    |
| Repeat-guest rate             |     0.046488    |     0.023359    |
| Net revenue after commission  |     4.1302e+06  |     5.77358e+06 |
| Est. rooms (capacity)         |   184           |   224           |
| Room-nights sold (stay dates) | 54025           | 65387           |
| Available room-nights         | 67344           | 81984           |
| Occupancy                     |     0.802224    |     0.797558    |
| RevPAR                        |    71.6142      |    83.548       |

### 8. Headline Cancellation Patterns

**lead_bucket**
| level   |   bookings |   cancellations |   cancel_rate |
|:--------|-----------:|----------------:|--------------:|
| 0-7     |      19635 |            1885 |      0.096002 |
| 8-30    |      18945 |            5283 |      0.27886  |
| 31-90   |      29528 |           11140 |      0.377269 |
| 91-180  |      26420 |           11819 |      0.44735  |
| 180+    |      24680 |           14071 |      0.570138 |

**deposit_type**
| level      |   bookings |   cancellations |   cancel_rate |
|:-----------|-----------:|----------------:|--------------:|
| No Deposit |     104460 |           29669 |      0.284023 |
| Non Refund |      14586 |           14493 |      0.993624 |
| Refundable |        162 |              36 |      0.222222 |

**market_segment**
| level         |   bookings |   cancellations |   cancel_rate |
|:--------------|-----------:|----------------:|--------------:|
| Aviation      |        235 |              52 |      0.221277 |
| Complementary |        728 |              89 |      0.122253 |
| Corporate     |       5282 |             991 |      0.187618 |
| Direct        |      12582 |            1934 |      0.153712 |
| Groups        |      19790 |           12094 |      0.611117 |
| Offline TA/TO |      24181 |            8301 |      0.343286 |
| Online TA     |      56408 |           20735 |      0.36759  |
| Undefined     |          2 |               2 |      1        |

**distribution_channel**
| level     |   bookings |   cancellations |   cancel_rate |
|:----------|-----------:|----------------:|--------------:|
| Corporate |       6651 |            1467 |      0.220568 |
| Direct    |      14610 |            2555 |      0.17488  |
| GDS       |        193 |              37 |      0.19171  |
| TA/TO     |      97749 |           40135 |      0.410592 |
| Undefined |          5 |               4 |      0.8      |

**customer_type**
| level           |   bookings |   cancellations |   cancel_rate |
|:----------------|-----------:|----------------:|--------------:|
| Contract        |       4072 |            1262 |      0.309921 |
| Group           |        574 |              58 |      0.101045 |
| Transient       |      89475 |           36493 |      0.407857 |
| Transient-Party |      25087 |            6385 |      0.254514 |

### 9. Outliers
| variable             |   q1 |   q3 |   iqr |   lower |   upper |   n_below |   n_above |   n_abs_z_gt_3 |   max |
|:---------------------|-----:|-----:|------:|--------:|--------:|----------:|----------:|---------------:|------:|
| adr                  | 69.5 |  126 |  56.5 |  -15.25 |  210.75 |         0 |      3863 |           1434 |   510 |
| lead_time            | 18   |  161 | 143   | -196.5  |  375.5  |         0 |      2981 |           1453 |   737 |
| total_nights         |  2   |    4 |   2   |   -1    |    7    |         0 |      5225 |           1703 |    69 |
| total_guests         |  2   |    2 |   0   |    2    |    2    |     22581 |     14578 |            154 |    55 |
| days_in_waiting_list |  0   |    0 |   0   |    0    |    0    |         0 |      3693 |           1867 |   391 |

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
