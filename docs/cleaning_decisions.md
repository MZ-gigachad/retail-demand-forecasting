# Data Cleaning Principles & Decisions Log

**Project:** Retail Demand Forecasting & Inventory Optimization Platform  
**Phase:** Week 1 – Data Engineering & Foundation (Day 4)  
**Author:** Mohammad Mozammil Hussain  
**Date:** October 2026  
**Status:** Approved & Implemented

---

## 1. Core Cleaning Principles

The cleaning pipeline transforms raw multi-source assembled data (`data/raw/retail_demand_raw.parquet`) into a clean, forecast-ready dataset (`data/processed/clean_sales.parquet`). To prevent silent data distortion and ensure enterprise auditability, the pipeline strictly adheres to 10 core principles:

1. **Never edit raw data:** Cleaning reads from `data/raw/` and outputs to `data/processed/`. Raw inputs remain strictly immutable.
2. **Flag, don't silently change:** Every modified, imputed, or capped value maintains a clear audit trail via boolean flag columns and preserves `Units_Sold_Raw`.
3. **Quarantine, don't silently drop:** Rows removed due to invalid schemas, unknown IDs, or out-of-range dates are archived in `data/processed/rejected_rows.parquet` alongside a specific `reason` code.
4. **Past-only statistics (Zero Lookahead Leakage):** Any statistic used to repair or calibrate a value (medians, seasonal lags, rolling scales) relies strictly on past observations ($t - k$ where $k \ge 1$), preventing future-to-past data leakage.
5. **Fit on training period only:** Macro-aggregates and seasonal climatology baselines (e.g., city-month weather medians) are computed strictly on data prior to the final 60-day test window (`fit_cutoff_test_days = 60`).
6. **Protect real commercial signal:** Demand spikes associated with active promotions (`Promotion = 1`), national holidays (`Holiday = 1`), or major festival windows (`Festival_Window = 1`) represent authentic customer shopping behavior and are safeguarded with an elevated threshold (`3.0x` multiplier).
7. **Zero is not missing:** Zero sales on an active shelf represents genuine intermittent retail demand (intermittent zero-demand occurs in ~69.8% of daily SKU observations). Missing values (`NaN`) denote unobserved periods. They are never treated interchangeably.
8. **Idempotent and deterministic:** Re-running the pipeline produces identical, bit-for-bit reproducible output datasets. All stochastic seeds and heuristics are deterministic.
9. **Fully configurable:** All operational thresholds, window sizes, and patterns reside in `config.yaml`, eliminating hardcoded magic numbers.
10. **Logged and ledger-balanced:** Every pipeline step records row counts before and after. The orchestrator asserts a strict row conservation identity:
   $$\text{Rows}_{\text{initial}} - \text{Rows}_{\text{quarantined}} + \text{Rows}_{\text{created}} = \text{Rows}_{\text{final}}$$

---

## 2. Cleaning Decisions Log

| # | Issue / Anomaly | Detection Rule | Treatment / Transformation | Business & Mathematical Rationale | Audit Flag Column |
|---|---|---|---|---|---|
| **1** | **ID Formatting Variance** | Strings with whitespace, lowercase letters, or irregular padding (e.g. `store_1 `, `prod 0007`). | Strip whitespace, uppercase, extract digits and format to canonical pattern: `STORE_001`, `PROD_0001`. | Consistent join keys across dimensional masters and time-series groupings. | None (normalized in place) |
| **2** | **Unknown Entities** | `Store_ID` not in `store_master.parquet` or `Product_ID` not in `product_master.parquet`. | Quarantine rows to `rejected_rows.parquet` with reason `unknown_store` or `unknown_product`. | Prevents unmapped, orphan observations without dimensional attributes from corrupting downstream models. | Quarantined (`reason`) |
| **3** | **Exact Duplicates** | Identical values across all columns. | Deduplicate keeping the first occurrence. | Eliminates redundant ingestion records. | None (logged in ledger) |
| **4** | **Conflicting Key Duplicates** | Same composite key `(Date, Store_ID, Product_ID)` but conflicting feature/target values. | Retain the record with the fewest `NaN` values (stable sort tiebreaker); quarantine dropped records with reason `conflicting_duplicate`. | Preserves highest information density without artificially summing daily aggregated sales. | Quarantined (`reason`) |
| **5** | **Invalid / Out-of-Range Dates** | `Date` is `NaT` or falls outside authoritative calendar window (`2011-01-29` to `2016-05-22`). | Quarantine rows with reason `invalid_date` or `date_out_of_range`. | Guarantees bounded temporal domain matching national holiday and weather matrices. | Quarantined (`reason`) |
| **6** | **Pre-Launch Item Periods** | Dates preceding the first valid price record of a store-SKU series (`Date < _first_price_date`). | Drop pre-launch rows and archive with reason `prelaunch`. | An item cannot have consumer demand before being listed on the shelf. Retaining artificial zeros creates severe zero-inflation and misleads models into predicting zero for new product introductions. | Quarantined (`reason`) |
| **7** | **Delisted Products** | Trailing period without price exceeding 28 consecutive days to the dataset end date (`(dmax - _last_price_date) > 28`). | Drop trailing discontinued records with reason `delisted_trailing`. | Delisted products have ceased commercial operations and should not be treated as ongoing out-of-stock events. | Quarantined (`reason`) |
| **8** | **Short-History Series** | Store-SKU combinations with total active lifespan $< 180$ days. | Drop series, archive with reason `short_history`, and list in `reports/series_dropped.csv`. | Insufficient seasonal history to compute yearly/quarterly rolling features or train reliable temporal models. | Quarantined (`reason`) |
| **9** | **Calendar Discontinuities** | Missing calendar days within a series' active lifespan ($t_{\text{launch}} \le \text{Date} \le t_{\text{max}}$). | Complete daily grid with `Row_Created = 1`. Re-attach authoritative dimensional attributes, holidays, and weather. Target initialized to `NaN`. | Time-series sequence models (LSTM) and autoregressive lags ($t-1, t-7, t-28$) require an uninterrupted, gap-free daily calendar. | `Row_Created` |
| **10** | **Negative Units Sold** | `Units_Sold < 0` (customer returns or reversed book entries). | Set `Units_Sold = NaN` and flag with `Negative_Fixed = 1`. Handled via seasonal-past imputation. | Negative counts corrupt Poisson/log-normal demand assumptions. Returns denote reverse logistics rather than negative consumer demand. | `Negative_Fixed` |
| **11** | **Missing Target Demand** | `Units_Sold` is `NaN` (from created grid rows or repaired negatives). | **Seasonal-Past Imputation:** Median of same day-of-week over past 1–4 weeks ($t-7, t-14, t-21, t-28$). Fallback: trailing 28-day past median. Fallback: 0 if no prior history. | Preserves strong weekly retail seasonality without lookahead bias. Never uses global means or forward-looking interpolation. | `Units_Imputed` |
| **12** | **Missing Shelf Price** | `Price` is `NaN` after launch date. | Forward-fill within series up to 90 days (`price_ffill_limit_days = 90`). Fallback: product base price from `product_master`. | Shelf retail prices are sticky; the last observed price is the best empirical estimate of ongoing price. | `Price_Imputed` |
| **13** | **Missing Promotion Information** | `Promotion` is `NaN`. | Recompute: `Promotion = 1` if `Discount_Pct >= 0.05`, else `0`. | Promotability is deterministically linked to price discounts relative to the regular reference price. | `Promotion_Recomputed` |
| **14** | **Missing Environmental Telemetry** | `Temperature` or `Rainfall_mm` is `NaN`. | Temperature forward-filled up to 3 days; remaining temperature and all rainfall filled using city $\times$ month medians computed strictly on training period ($t \le T - 60$). | Rainfall is stochastic and bursty (never forward-fill rain). Climatological month medians provide robust seasonal approximations without future leakage. | `Temp_Imputed` |
| **15** | **Missing Inventory on Hand** | `Inventory` is `NaN` after launch. | Forward-fill up to 3 days within store-SKU series (`inventory_ffill_limit_days = 3`). | Short stock recording gaps can safely assume steady inventory buffers. | `Inventory_Imputed` |
| **16** | **Anomalous Demand Outliers** | `Units_Sold > cap` where $\text{cap} = \text{med}_{28} + z \times \text{scale}_{28}$ and $(\text{Units} - \text{med}) \ge 5$. | **Winsorize / Cap:** Cap value at $\lceil \text{cap} \rceil$ and preserve initial value in `Units_Sold_Raw`. If on promotion, holiday, or festival window, multiply threshold by $3.0\times$. | Extreme uncharacteristic data entry errors or one-off institutional bulk purchases distort model gradients; capping protects against explosive errors while safeguarding true promotional spikes. | `Outlier_Capped` |
| **17** | **Stockout Censored Demand** | `Inventory == 0` at prior close and `Units_Sold == 0`. | Flag with `Possible_Censored = 1`. Values remain unmodified. | Unobserved true demand due to zero stock on shelf represents censored demand. Flagging alerts downstream evaluation. | `Possible_Censored` |
| **18** | **Dormant SKU Series** | $\ge 90$ consecutive days of zero sales following launch. | Flag with `Dormant_Flag = 1`. Values remain unmodified. | Identifies obsolete or de-prioritized merchandise for supply chain reviews and segmented error reporting. | `Dormant_Flag` |
| **19** | **Revenue Inconsistency** | `abs(Revenue - Units_Sold * Price) > 0.01`. | Recompute `Revenue = round(Units_Sold * Price, 2)`. | Enforces absolute arithmetic accounting consistency between units, price, and top-line sales. | None (recomputed) |

---

## 3. Modeling Target Policy: Training vs. Evaluation

A critical methodological decision in demand forecasting is whether models should be trained and evaluated on raw observed sales or cleaned demand:

1. **Training Target (`Units_Sold`):**
   - Forecasting algorithms (Prophet, LSTM, CatBoost) are trained on the **cleaned and winsorized** `Units_Sold`.
   - *Rationale:* Eliminates catastrophic gradient swings caused by data entry anomalies, ensures continuity across completed calendar dates, and prevents models from learning artificial negative values.
2. **Evaluation Target (`Units_Sold_Raw` vs. `Units_Sold`):**
   - Primary benchmark metrics (WMAPE, MAE, RMSE) in Day 14 will be reported against **both** targets.
   - For real-world business alignment, evaluation against `Units_Sold_Raw` on unmodified rows demonstrates genuine predictive capability on raw observed customer demand, while comparison against cleaned `Units_Sold` demonstrates structural fit.
3. **Audit Trail Guarantee:**
   - `Units_Sold_Raw` is captured immediately upon ingestion before any cleaning transformations are executed and persists in `clean_sales.parquet` alongside all metadata flags (`Units_Imputed`, `Outlier_Capped`, `Negative_Fixed`).

