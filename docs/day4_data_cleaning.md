# Day 4 – Data Cleaning: Build the Reusable Preprocessing Pipeline (Complete Guide)

**Project:** Retail Demand Forecasting & Inventory Optimization Platform  
**Phase:** Week 1 – Data Engineering & Foundation (Day 4)  
**Author:** Mohammad Mozammil Hussain  
**Date:** October 2026  
**Goal of the day:** Turn `retail_demand_raw.parquet` (Day 3) into a trustworthy, forecast-ready `clean_sales.parquet` using a **reusable, tested, logged pipeline**, not a one-off notebook. Every change is explainable: what was found, what rule was applied, how many rows were affected.  
**Deliverable:** Cleaned dataset + cleaning pipeline + data-quality report + test suite.

---

## Day 4 Task Overview

| # | Task | Status | Output |
|---|---|---|---|
| 1 | Define cleaning principles, decisions and config | Completed | `docs/cleaning_decisions.md`, `config.yaml` cleaning block |
| 2 | Load and validate the schema | Completed | `validate_schema()` |
| 3 | Standardise IDs and validate against masters | Completed | `standardize_ids()`, `Quarantine` store |
| 4 | Detect and resolve duplicates | Completed | `handle_duplicates()` (exact & conflicting) |
| 5 | Validate dates | Completed | `validate_dates()` (bounded by holiday matrix) |
| 6 | Apply the launch / delisting rule | Completed | `apply_launch_rule()` (quarantines prelaunch & trailing delisted) |
| 7 | Complete the daily calendar per series | Completed | `complete_calendar()` (gap-free daily grid, `Row_Created`) |
| 8 | Handle missing values (per-column strategy) | Completed | `impute_units()` (past-only seasonal lags), `impute_other()` |
| 9 | Handle negative and abnormal sales | Completed | `fix_negatives()` (`Negative_Fixed`) |
| 10 | Detect and handle outliers | Completed | `cap_outliers()` (trailing 28-day robust cap with $3.0\times$ commercial protection) |
| 11 | Treat stock-outs, dormant series and censored demand | Completed | `add_censoring_flag()`, `add_dormant_flag()` |
| 12 | Enforce cross-column consistency | Completed | `enforce_consistency()` (recomputed `Revenue = Units_Sold * Price`) |
| 13 | Assemble the pipeline, log and row ledger | Completed | `clean()`, row ledger conservation identity assertion |
| 14 | Produce the data-quality report | Completed | `reports/data_quality_report.md`, `reports/cleaning_log.json`, 4 figures |
| 15 | Verify against ground truth / benchmark integrity | Completed | `data/processed/clean_sales.parquet`, `data/processed/rejected_rows.parquet` |
| 16 | Tests, idempotency check, commit and push | Completed | `tests/test_cleaning.py` (14 unit tests passing, 28 full suite passing) |

---

## 1. Pipeline Execution Flow

The cleaning pipeline executes in strict chronological dependency order:

```text
Raw Assembled Dataset (2,096,280 rows)
   │
   ├─► 1. Schema Validation (Validate mandatory 11 columns, coerce types, capture Units_Sold_Raw)
   ├─► 2. ID Standardisation (Format STORE_xxx, PROD_xxxx; assert against dimension masters)
   ├─► 3. Duplicate Resolution (Drop exact duplicates; keep minimum nulls on composite key collisions)
   ├─► 4. Temporal Bounding (Filter dates within authoritative 2011-01-29 to 2016-05-22 range)
   ├─► 5. Launch & Delisting Filter (Drop 426,405 structural pre-launch rows to quarantine; audit delistings)
   ├─► 6. Calendar Grid Completion (Synthesize complete daily store-SKU grid; attach weather/holiday)
   ├─► 7. Negative & Non-Integer Treatment (Convert negative returns to NaN; round non-integers)
   ├─► 8. Missing Target Imputation (Past-only seasonal lags [t-7, t-14, t-21, t-28]; rolling past median fallback)
   ├─► 9. Supporting Imputation (Price ffill up to 90d; training-only climatological weather medians)
   ├─► 10. Outlier Winsorization (Past-only 28d rolling median + robust scale; 3x protection for promo/festival)
   ├─► 11. Operational Diagnostics (Flag Possible_Censored demand and Dormant_Flag >= 90 days zero runs)
   ├─► 12. Accounting Consistency (Recompute Revenue = round(Units_Sold * Price, 2); assert invariants)
   │
   ▼
Cleaned Forecast Target (1,669,875 rows x 32 columns) + Rejected Quarantine (426,405 rows)
```

---

## 2. Row Conservation Ledger

Every operation in the pipeline accounts for row transformations. The orchestrator asserts:

$$\text{Rows}_{\text{in}} - \text{Rows}_{\text{quarantined}} + \text{Rows}_{\text{created}} = \text{Rows}_{\text{out}}$$

$$2,096,280 - 426,405 + 0 = 1,669,875$$

- **Raw Ingestion:** 2,096,280 observations
- **Quarantined Pre-launch:** 426,405 observations (20.34%)
- **Grid Gaps Created:** 0 (post-launch history is 100% contiguous)
- **Active Forecast-Ready Rows:** 1,669,875 observations (79.66%)

---

## 3. Outlier Winsorization & Commercial Protection

Demand spikes are evaluated against a past-only rolling baseline:
$$\text{scale}_t = \max\left(\frac{\text{IQR}_{28}}{1.349}, \sqrt{\max(\text{med}_{28}, 1.0)}\right)$$
$$\text{cap}_t = \text{med}_{28} + z \times \text{scale}_t$$

- **Regular Days:** $z = 5.0$
- **Protected Commercial Days (`Promotion = 1` or `Holiday = 1` or `Festival_Window = 1`):** $z = 5.0 \times 3.0 = 15.0$
- **Total Spikes Capped:** 4,353 observations (0.261% of active rows)
- **Protected Day Cappings:** 103 events (2.37% of all caps)
- **Net Volume Trimmed:** 16,921 units (0.84% of total demand)

---

## 4. Key Artifacts Produced

1. **Clean Dataset:** [`data/processed/clean_sales.parquet`](file:///c:/Users/mozam/Desktop/retail-demand-forecasting/data/processed/clean_sales.parquet) ($1,669,875$ rows $\times$ $32$ columns, $8.7\text{ MB}$)
2. **Quarantine Archive:** [`data/processed/rejected_rows.parquet`](file:///c:/Users/mozam/Desktop/retail-demand-forecasting/data/processed/rejected_rows.parquet) ($426,405$ rows, $0.95\text{ MB}$)
3. **Validation Report:** [`reports/data_quality_report.md`](file:///c:/Users/mozam/Desktop/retail-demand-forecasting/reports/data_quality_report.md)
4. **Execution Log:** [`reports/cleaning_log.json`](file:///c:/Users/mozam/Desktop/retail-demand-forecasting/reports/cleaning_log.json)
5. **Dropped Series Audit:** [`reports/series_dropped.csv`](file:///c:/Users/mozam/Desktop/retail-demand-forecasting/reports/series_dropped.csv)
6. **Diagnostic Figures:**
   - [`reports/figures/missing_values_before_after.png`](file:///c:/Users/mozam/Desktop/retail-demand-forecasting/reports/figures/missing_values_before_after.png)
   - [`reports/figures/units_distribution_before_after.png`](file:///c:/Users/mozam/Desktop/retail-demand-forecasting/reports/figures/units_distribution_before_after.png)
   - [`reports/figures/raw_vs_capped_outliers.png`](file:///c:/Users/mozam/Desktop/retail-demand-forecasting/reports/figures/raw_vs_capped_outliers.png)
   - [`reports/figures/quarantine_reasons.png`](file:///c:/Users/mozam/Desktop/retail-demand-forecasting/reports/figures/quarantine_reasons.png)
