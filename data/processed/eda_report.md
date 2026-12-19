# Exploratory Data Analysis (EDA) Report

> **Dataset Notice:** `SYNTHETIC DEMONSTRATION DATASET (365 days, 6 campus buildings)` — synthetic demonstration data; valid high-consumption readings are preserved (flagged only, never removed).

## Overall Statistics

- **Records:** `2190` across `6` buildings (`365` days)
- **Date Range:** `2025-12-18` to `2026-12-17`
- **Total Consumption:** `1,273,530.64 kWh`
- **Mean / Std:** `581.52 kWh` / `220.82 kWh`
- **Min / Median / Max:** `55.27` / `581.64` / `1,178.39 kWh`
- **Weekday vs. Weekend Mean:** `647.82 kWh` vs. `415.14 kWh` (`-35.92%`)

## Building-Wise Summary

| ID | Building | Mean (kWh) | Std (kWh) | Min (kWh) | Max (kWh) | Weekday Mean | Weekend Mean | Weekend vs Weekday |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BLD-01 | Main Block | 762.60 | 215.04 | 309.71 | 1178.39 | 887.55 | 449.04 | -49.41% |
| BLD-02 | Computer Lab | 577.98 | 107.20 | 319.47 | 776.75 | 634.91 | 435.11 | -31.47% |
| BLD-03 | Library | 471.11 | 66.09 | 239.30 | 624.62 | 500.71 | 396.81 | -20.75% |
| BLD-04 | Mechanical Block | 621.00 | 226.31 | 113.21 | 894.21 | 757.88 | 277.48 | -63.39% |
| BLD-05 | Hostel | 757.07 | 89.99 | 542.07 | 994.17 | 733.33 | 816.64 | +11.36% |
| BLD-06 | Administration Block | 299.37 | 120.09 | 55.27 | 436.87 | 372.54 | 115.72 | -68.94% |

## Outlier Analysis (IQR & Z-Score, Non-Destructive)

| ID | Building | Q1 | Q3 | Lower Fence | Upper Fence | IQR Outliers | |Z|>3 Outliers |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BLD-01 | Main Block | 524.45 | 924.72 | -75.95 | 1525.12 | 0 | 0 |
| BLD-02 | Computer Lab | 494.90 | 661.98 | 244.28 | 912.60 | 0 | 0 |
| BLD-03 | Library | 431.47 | 519.67 | 299.17 | 651.97 | 3 | 1 |
| BLD-04 | Mechanical Block | 354.91 | 789.52 | -297.00 | 1441.43 | 0 | 0 |
| BLD-05 | Hostel | 689.12 | 820.22 | 492.47 | 1016.87 | 0 | 0 |
| BLD-06 | Administration Block | 154.91 | 386.14 | -191.93 | 732.98 | 0 | 0 |
