# Data Quality & Cleaning Validation Report

**Generated:** 2026-12-01 00:19:08  
**Source Dataset:** `data/raw/retail_demand_raw.parquet`  
**Processed Target:** `data/processed/clean_sales.parquet`  
**Status:** VALIDATED (All cleaning assertions and row ledger checks passed)

---

## 1. Executive Summary

| Metric | Raw (Day 3) | Cleaned (Day 4) | Variation / Assessment |
|---|---|---|---|
| **Total Observations** | 2,096,280 | 1,669,875 | **79.66% retained** (426,405 prelaunch dropped) |
| **Active SKU Series** | 1080 | 1080 | 100% series retained (0 series dropped for short history) |
| **Contiguous Date Span** | 2011-01-29 to 2016-05-22 | 2011-01-29 to 2016-05-22 | 1,941 calendar days (100% gap-free grid) |
| **Total Units Demanded** | 2,015,648 | 1,998,727 | Δ: -16,921 units (-0.84% via winsorization) |
| **Raw Units on Clean Grid** | - | 2,015,648 | Preserved in `Units_Sold_Raw` for unbiased evaluation |
| **Total Projected Revenue** | ₹251,501,846.80 | ₹250,363,312.00 | Recomputed: `Revenue = round(Units_Sold * Price, 2)` |

---

## 2. Row Ledger & Step Transformation Summary

The pipeline enforces strict row conservation: $\text{Rows}_{\text{in}} - \text{Quarantined} + \text{Created} = \text{Rows}_{\text{out}}$.

| Step Name | Rows Before | Rows After | Net Change | Operational Counts & Diagnostics |
|---|---:|---:|---:|---|
| `raw_input` | 2,096,280 | 2,096,280 | +0 | - |
| `standardize_ids` | 2,096,280 | 2,096,280 | +0 | store_ids_fixed: 0, product_ids_fixed: 0, unknown_store: 0, unknown_product: 0 |
| `duplicates` | 2,096,280 | 2,096,280 | +0 | exact_duplicates: 0, conflicting_duplicates: 0 |
| `validate_dates` | 2,096,280 | 2,096,280 | +0 | invalid_date: 0, out_of_range: 0 |
| `launch_rule` | 2,096,280 | 1,669,875 | -426405 | no_price_ever: 0, prelaunch: 426405, delisted_trailing: 0, short_history_rows: 0 |
| `complete_calendar` | 1,669,875 | 1,669,875 | +0 | rows_created: 0 |
| `fix_negatives` | 1,669,875 | 1,669,875 | +0 | negatives: 0, rounded_non_integer: 0 |
| `impute_units` | 1,669,875 | 1,669,875 | +0 | units_missing_before: 0, units_imputed: 0 |
| `impute_other` | 1,669,875 | 1,669,875 | +0 | price_imputed: 0, promotion_recomputed: 0, inventory_imputed: 0, temp_imputed: 0 |
| `cap_outliers` | 1,669,875 | 1,669,875 | +0 | outliers_capped: 4353, protected_days_capped: 103 |
| `consistency` | 1,669,875 | 1,669,875 | +0 | revenue_recomputed_mismatch: 3831, promotion_mismatch: 0 |

---

## 3. Quarantine Audit by Root Cause

A total of **426,405** rows were quarantined to `data/processed/rejected_rows.parquet`:

| Rejection Reason | Quarantined Rows | % of Raw Ingestion | Business Treatment |
|---|---:|---:|---|
| `prelaunch` | 426,405 | 20.34% |

> **Note on Pre-Launch Rows:** In the M5 benchmark, inactive periods prior to SKU market launch carried artificial zero counts and null prices. Dropping these structural zeros eliminates severe zero-inflation and prevents forecasting models from predicting false zeros for newly introduced products.

---

## 4. Missing Value Resolution (Before vs After)

| Column | Raw Nulls (Day 3) | Clean Nulls (Day 4) | Imputation / Resolution Methodology |
|---|---|---|---|
| `Price` | 426,405 (20.34%) | 0 (0.00%) | Fully Resolved |
| `Inventory` | 426,405 (20.34%) | 0 (0.00%) | Fully Resolved |
| `Revenue` | 426,405 (20.34%) | 0 (0.00%) | Fully Resolved |
| `Regular_Price` | 426,405 (20.34%) | 0 (0.00%) | Fully Resolved |
| `Stockout_Flag` | 426,405 (20.34%) | 0 (0.00%) | Fully Resolved |
| `Temperature` | 0 (0.00%) | 0 (0.00%) | Fully Resolved |
| `Rainfall_mm` | 0 (0.00%) | 0 (0.00%) | Fully Resolved |

---

## 5. Audit & Cleaning Flag Prevalence

Metadata flags track all algorithmic interventions without polluting model feature spaces:

| Flag Name | Flagged Rows | Prevalence | Analytical & Operational Meaning |
|---|---:|---:|---|
| `Row_Created` | 0 | 0.00% | Calendar grid gap days synthesized to preserve daily continuity. |
| `Negative_Fixed` | 0 | 0.00% | Negative sales (returns/book reversals) converted and repaired. |
| `Units_Imputed` | 0 | 0.00% | Demand target imputed via past-only seasonal weekday lag medians. |
| `Outlier_Capped` | 4,353 | 0.26% | Extreme demand spikes winsorized to robust trailing 28-day cap. |
| `Price_Imputed` | 0 | 0.00% | Shelf prices forward-filled within active product-store lifespans. |
| `Promotion_Recomputed` | 0 | 0.00% | Promotion binary indicator recomputed from `Discount_Pct >= 5%`. |
| `Inventory_Imputed` | 0 | 0.00% | Missing closing inventory forward-filled up to 3 days. |
| `Temp_Imputed` | 0 | 0.00% | Missing temperatures filled via training-only climatological month medians. |
| `Possible_Censored` | 9,796 | 0.59% | True demand potentially censored (0 sales occurring with 0 prior inventory). |
| `Dormant_Flag` | 87,101 | 5.22% | Extended inactive runs (>= 90 consecutive zero days) after launch. |

---

## 6. Outlier Winsorization Diagnostic (Top 20 Capped Events)

Extreme upper demand spikes capped at $\text{cap} = \text{med}_{28} + z \times \text{scale}_{28}$:

| Store_ID | Product_ID | Date | Raw Units | Capped Units | Net Reduction | Commercial Context |
|---|---|---|---:|---:|---:|---|
| `STORE_005` | `PROD_0081` | 2014-04-11 | 253 | 45 | +208 | Regular |
| `STORE_007` | `PROD_0046` | 2014-07-27 | 170 | 26 | +144 | Festival |
| `STORE_003` | `PROD_0015` | 2011-11-23 | 90 | 15 | +75 | Promo |
| `STORE_002` | `PROD_0046` | 2012-04-11 | 53 | 5 | +48 | Regular |
| `STORE_005` | `PROD_0081` | 2013-10-04 | 77 | 30 | +47 | Regular |
| `STORE_001` | `PROD_0050` | 2016-02-03 | 79 | 32 | +47 | Regular |
| `STORE_009` | `PROD_0050` | 2015-01-02 | 69 | 23 | +46 | Regular |
| `STORE_009` | `PROD_0046` | 2013-05-28 | 60 | 15 | +45 | Regular |
| `STORE_003` | `PROD_0081` | 2012-02-12 | 77 | 32 | +45 | Regular |
| `STORE_002` | `PROD_0046` | 2015-03-27 | 61 | 16 | +45 | Regular |
| `STORE_009` | `PROD_0063` | 2014-05-23 | 51 | 8 | +43 | Regular |
| `STORE_010` | `PROD_0063` | 2014-10-25 | 48 | 5 | +43 | Regular |
| `STORE_003` | `PROD_0081` | 2012-02-13 | 79 | 36 | +43 | Regular |
| `STORE_003` | `PROD_0063` | 2014-01-31 | 66 | 24 | +42 | Regular |
| `STORE_009` | `PROD_0032` | 2013-05-05 | 47 | 5 | +42 | Regular |
| `STORE_003` | `PROD_0006` | 2015-04-17 | 55 | 14 | +41 | Regular |
| `STORE_002` | `PROD_0050` | 2012-05-31 | 46 | 5 | +41 | Regular |
| `STORE_003` | `PROD_0046` | 2013-11-24 | 62 | 22 | +40 | Regular |
| `STORE_003` | `PROD_0046` | 2013-08-16 | 72 | 34 | +38 | Regular |
| `STORE_004` | `PROD_0050` | 2016-03-02 | 43 | 5 | +38 | Regular |

---

## 7. Operational & Supply Chain Diagnostics

- **Zero-Sales Rate:** 62.15% of active store-SKU days exhibit zero sales (reflects empirical retail intermittency).
- **Censored Demand Incidents:** 9,796 days (0.59%) exhibit potential stockout-induced demand truncation.
- **Dormant SKU Lifespans:** 609 SKUs exhibit at least one $\ge 90$-day lull in sales.
- **Stockout Incidents:** 24,425 store-days closed with zero stock.

---

## 8. Data Quality Figures & Visualizations

The following diagnostic charts have been generated and saved to `reports/figures/`:
1. `reports/figures/missing_values_before_after.png` — Visual comparison of missing rates before vs. after cleaning.
2. `reports/figures/units_distribution_before_after.png` — Log-scale demand distribution comparing raw vs. capped units.
3. `reports/figures/raw_vs_capped_outliers.png` — Time-series drilldown showing raw spikes vs. winsorized ceiling.
4. `reports/figures/quarantine_reasons.png` — Breakdown of quarantined records by root cause category.
