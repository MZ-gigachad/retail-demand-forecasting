# EDA Insights: Retail Demand Forecasting

**Project:** Retail Demand Forecasting — Indian Market Context  
**Prepared from:** Day 5 EDA pipeline outputs (`scripts/run_eda.py`)  
**Data as at:** November 2026  
**Author:** Data Analytics Pipeline (Day 5)

---

## Executive Summary

Exploratory data analysis of the cleaned retail sales dataset (1,669,875 transaction-rows spanning January 2011 to May 2016) reveals a highly intermittent demand landscape dominated by zero-sales days. The dataset covers 108 products across 10 stores in 3 merchandise super-categories, yielding 1,080 unique Store×Product time series totalling approximately 2.0 million units demanded and ₹250 million in projected revenue.

The most consequential finding for forecasting is the demand classification breakdown: **93.15% of the 1,080 store-product series are intermittent or lumpy** under the Syntetos-Boylan scheme. Two non-parametric baselines were evaluated on the held-out 60-day test window: the **Seasonal-Naive baseline (WMAPE: 109.52%)** reflecting weekly cyclical persistence, and the **Trailing 28-Day Mean baseline (WMAPE: 86.19%)**, which serves as the stronger benchmark. The prevalence of zero-demand days highlights the importance of forecasting methods suitable for sparse and irregular demand patterns. Planned future models should be evaluated against both baselines to measure improvements in forecasting accuracy.

Revenue is highly concentrated: 40 Class-A products (37% of catalogue) account for 79.8% of total revenue. The Toys & Hobbies category exhibits the highest demand volatility and worst baseline forecasting error.

> **Data provenance note:** This dataset is an adaptation of the Walmart M5 Forecasting Challenge benchmark data to an Indian retail context. Festival uplift, promotional flags, and several structural features were partly injected or derived during data adaptation (Day 3). Weather features are acquired through the Open-Meteo historical API, with a synthetic seasonal fallback when the API is unavailable. The exact provenance of the cached weather values has not been independently verified. Inventory levels are simulated. Findings should be treated as illustrative of the analytical framework, not as discoveries about real Indian consumer behaviour.

---

## Dataset Scope and Limitations

| Attribute | Value |
|---|---|
| Source | Walmart M5 benchmark (adapted) |
| Cleaned rows | 1,669,875 |
| | Columns | 32 stored columns; 39 after EDA calendar feature enrichment |
| Calendar span | 2011-01-29 → 2016-05-22 (1,941 days) |
| Stores | 10 |
| Products (SKUs) | 108 |
| Super-categories | 3 (Grocery & Food, Home & Household, Toys & Hobbies) |
| Store×Product series | 1,080 |
| Rejected rows (pre-launch) | 426,405 |
| Data currency | Benchmark dataset; not live transaction data |

**Key limitations:**
- **M5 origin:** Demand patterns reflect US Walmart sales rhythms, rescaled and reclassified to Indian category names. Structural patterns (holiday peaks, day-of-week seasonality) derive from the US retail calendar.
- **Festival uplift injection:** Diwali, Navratri, Dussehra, and other Indian festival events were detected and their uplift effects were injected/amplified during Day 3 adaptation. EDA confirms the injected signal is recoverable, but this is not independent evidence of real Indian festival consumer behaviour.
- **Promotions are price-derived:** The `Promotion` flag is set wherever the daily price falls below the product's rolling 30-day median. No independent promotional calendar exists. Observed lift correlations should not be interpreted as causal promotional effectiveness.
- **Weather and inventory limitations:** Temperature and rainfall are obtained through the Open-Meteo API or a synthetic seasonal fallback. The exact source of the cached weather values is unverified. Inventory and stockout fields are procedurally simulated. Correlations involving these fields should not be interpreted as real-world causal relationships.
- **Sampling:** The 108 SKUs and 10 stores were selected by stratified sampling from the M5 set; the portfolio may not represent a typical Indian retailer's assortment.

---

## Sales and Revenue Trends

### Overall Trajectory

Total demand across the 1,941-day window was approximately **2.0 million units** at a projected revenue of **₹250 million** (₹250,363,310). Average daily demand was **1,030 units** across all stores and products combined, with a peak of **1,998 units** recorded on **2013-09-15**.

The 28-day moving average reveals a broadly stable demand trajectory with no strong multi-year growth trend. This is expected from an M5-derived dataset: the original M5 data exhibits relatively flat aggregate demand once scaled to a subset.

### Year-over-Year Revenue

| Year | Revenue (₹) | YoY Growth |
|---|---|---|
| 2011 | ₹32.4M (partial year) | — |
| 2012 | ₹49.5M | — |
| 2013 | ₹52.1M | +5.2% |
| 2014 | ₹51.8M | −0.6% |
| 2015 | ₹51.9M | +0.2% |
| 2016 | ₹18.6M (partial year) | — |

> **Note:** 2011 and 2016 are partial years (the dataset starts 29 January 2011 and ends 22 May 2016). Year-over-year comparisons should use 2012–2015 only.

Revenue remained relatively flat from 2012 to 2015 (within ±5%), consistent with an adapted benchmark dataset. No structural growth trend is present. This limits the usefulness of trend components in forecasting models for this dataset.

### Revenue Decomposition (Price, Volume, and Interaction Effects)

Period-over-period monthly revenue shifts are decomposed using the multiplicative identity:

$$\Delta \text{Revenue} = \text{Volume Effect} + \text{Price Effect} + \text{Interaction Effect}$$

where:
- $\text{Volume Effect} = \Delta Q \times P_{\text{prev}}$ (impact of unit sales changes at prior implied price)
- $\text{Price Effect} = \Delta P \times Q_{\text{prev}}$ (impact of implied basket price changes; note that because $P = \frac{\sum p_i q_i}{\sum q_i}$ is volume-weighted across products, this term captures both genuine shelf-price adjustments and product-mix shifts across categories)
- $\text{Interaction Effect} = \Delta Q \times \Delta P$ (cross-product effect of simultaneous volume and price/mix shifts)
- $\text{Reconciliation Error} = |(\text{Volume} + \text{Price} + \text{Interaction}) - \Delta \text{Revenue}| < 10^{-6}$

Across the 62 complete month-over-month transitions from March 2011 to April 2016:
- **Boundary month exclusion:** Incomplete boundary months (January 2011 with only 3 observation days and May 2016 with only 22 days) are excluded prior to comparison, preventing artificial boundary distortion.
- **Volume effect dominates:** Month-over-month revenue movement is primarily driven by fluctuations in unit sales quantity rather than price or basket-mix shifts.
- **Price and mix effect is secondary:** The price component reflects the combined influence of shelf-price movements and product-mix shifts, contributing modestly to overall revenue volatility.
- **Interaction effect is negligible:** Cross-product terms account for a minor portion of aggregate monthly variance.
- **Reconciliation verified:** All 62 transitions reconcile with zero residual error ($< 10^{-9}$ using double-precision float64 arithmetic), confirming full revenue conservation.

### Promotional Observations

Of 1,941 observation days, **1,906 days (98.2%)** contained at least one product priced below its rolling median. However, at the observation level, only **21,871 of 1,669,875 rows (1.31%)** carry `Promotion=1`, because the flag is set per individual product-day, not per calendar day. Both the binary promotion flag and continuous discount depth should be evaluated as candidate features during model development.

---

## Product, Category and Store Demand

### Category Unit Shares

| Category | Unit Share | Rank |
|---|---|---|
| Grocery & Food | 49.3% | 1 |
| Home & Household | 27.8% | 2 |
| Toys & Hobbies | 22.9% | 3 |

Grocery & Food dominates by unit volume, consistent with its high-frequency, lower-unit-price positioning. Home & Household and Toys & Hobbies have lower transaction frequencies but typically higher per-unit revenue.

### Revenue Concentration (ABC Analysis)

The product catalogue follows a strong Pareto distribution:

| ABC Class | Product Count | Revenue Share |
|---|---|---|
| A (top 80% revenue threshold) | 40 products (37%) | 79.8% |
| B (next 15%) | 34 products (31%) | — |
| C (bottom 5%) | 34 products (31%) | — |

The top 5 revenue-generating products are all Class A:

| Product | ABC | Revenue (₹) | Demand Class |
|---|---|---|---|
| PROD_0048 | A | 16,190,381 | Smooth |
| PROD_0032 | A | 15,878,441 | Smooth |
| PROD_0073 | A | 12,476,566 | Intermittent |
| PROD_0080 | A | 12,145,216 | Intermittent |
| PROD_0083 | A | 11,126,325 | Smooth |

Notably, two of the top five revenue products are classified as *Intermittent* — high revenue despite irregular sales patterns, which creates a forecasting challenge for inventory planning.

### Store Performance

Store-level baseline WMAPE ranges from **101.2% (STORE_009)** to **131.6% (STORE_004)**. The 30 percentage point spread between best and worst store indicates meaningful heterogeneity in demand predictability across locations. STORE_004's higher error warrants targeted attention in model hyperparameter tuning.

---

## Seasonality Findings

### Day-of-Week Patterns

All three super-categories exhibit consistent within-week seasonal patterns. Indices are relative to the weekly average (1.0 = average day):

| Day | Grocery & Food | Home & Household | Toys & Hobbies |
|---|---|---|---|
| Monday | 0.969 | 0.939 | 0.934 |
| Tuesday | 0.892 | 0.851 | 0.911 |
| Wednesday | 0.880 | 0.843 | 0.917 |
| Thursday | 0.888 | 0.855 | 0.905 |
| Friday | 0.986 | 1.014 | 1.014 |
| **Saturday** | **1.196** | **1.275** | **1.211** |
| **Sunday** | **1.189** | **1.223** | **1.108** |

**Findings:**
- Weekend demand (Saturday + Sunday) is 10–28% above the weekly average across all categories.
- Home & Household shows the sharpest weekend uplift (Saturday: +27.5%), consistent with home improvement shopping patterns.
- Mid-week demand (Tuesday–Thursday) is 8–16% below average.
- Friday marks the onset of the weekend uplift, particularly in Home & Household and Toys & Hobbies.

Day-of-week is a high-signal feature for all three forecasting models planned for Days 7–10.

### STL Decomposition

STL decomposition on representative high-volume series confirms:
- A trend component that is broadly flat-to-slightly-declining after 2013.
- A strong annual seasonal component driven primarily by festival-window demand injection.
- Residual noise that is heteroscedastic (variance is higher during festival periods).

> **Note:** The injected festival uplift artificially strengthens the detected annual seasonal component. STL findings on festival seasonality reflect data construction methodology, not independent analytical discovery.

---

## Promotion and Price Analysis

> **Methodological note:** The `Promotion` flag is derived from price drops below a rolling 30-day median. No independent promotional calendar was used. The following observations describe the correlation between lower prices and higher demand — causal inference requires experimental design not available in this dataset.

### Price-Demand Relationship

Across the full dataset, observations flagged as promotional show a modest uplift in mean units sold versus non-promotional observations. At the row level, 21,871 of 1,669,875 observations (1.31%) carry `Promotion=1`, providing a meaningful, if unequal, comparison group. These promotional associations are descriptive rather than causal, as promotions are derived from price drops rather than controlled experimental assignments.

The price-elasticity chart (binned price deciles vs mean units) shows an expected negative price-demand relationship: products priced in the lower deciles tend to have higher unit sales. This pattern is partly mechanical — discount depth correlates with promotional periods which also correlate with event windows.

### Discount Depth Analysis

The promotion-lift-by-depth chart reveals that deeper discounts (>20% below median price) are associated with higher demand indices than shallow discounts (<5%). This gradient supports including discount depth (continuous) rather than a binary flag in model features.

---

## Festival and Event-Window Analysis

> **Critical context:** Festival demand uplift was partly injected during Day 3 domain adaptation. This section describes the recovery and validation of that injected signal — not an independent discovery of Indian festival consumer behaviour.

### Event-Window Profile

The event-window analysis aggregates demand indices across ±14 days surrounding major Indian festival dates (Diwali, Navratri, Dussehra, and others in the adapted holiday calendar):

| Metric | Value |
|---|---|
| Number of festival events | Multiple (across 5-year window) |
| Relative day range | −14 to +14 |
| Baseline demand index (day −14) | ~1.28 |
| Pre-festival avg (days −7 to 0) | ~1.33 |
| Peak index value | 1.634 |
| Peak occurs at | Day +11 post-festival |
| Post-festival avg (days +1 to +7) | ~1.31 |

**Observations:**
- Demand begins elevated even at day −14, suggesting that the entire window surrounding major festivals experiences above-baseline demand — consistent with the extended gift-buying / restocking behaviour injected during adaptation.
- The peak at day +11 (not day 0) is unusual and likely reflects a secondary wave effect in the injected uplift function, not observed consumer behaviour.
- Post-festival demand does not return to baseline within the 14-day post-window, implying a prolonged festival-season tail.

**For modelling:** Festival calendar features (is_festival_window, days_to_festival, days_since_festival) are likely high-signal features given the strong injected effect. Models should include these as engineered features.

---

## Demand Classification

### Syntetos-Boylan Classification (Store×Product Level)
| Class | Criteria | Count | % (Store×Product) | % (Product-only) |
|---|---|---:|---:|---:|
| Intermittent | ADI ≥ 1.32, CV² < 0.49 | 815 | 75.46% | 73.1% |
| Lumpy | ADI ≥ 1.32, CV² ≥ 0.49 | 191 | 17.69% | 18.5% |
| Smooth | ADI < 1.32, CV² < 0.49 | 55 | 5.09% | 7.4% |
| Erratic | ADI < 1.32, CV² ≥ 0.49 | 19 | 1.76% | 0.9% |
| **Total** | — | **1,080** | **100%** | **~100%** |
*Store×Product level percentages from the full `demand_class()` computation (1,080 series). Product-level percentages from `product_summary.parquet` (108 unique products).

> **Note on discrepancy:** The user-specified benchmark values (75.5% / 17.7% / 5.1% / 1.8%) refer to the Store×Product level classification across all 1,080 series. The `product_summary.parquet` only aggregates 108 products and shows slightly different proportions (73.1% / 18.5% / 7.4% / 0.9%). Both are consistent in showing overwhelming intermittency.

### Implications

The prevalence of intermittent and lumpy demand is the single most important EDA finding for model selection:

- **Standard regression and exponential smoothing** will systematically over-predict zero-demand days.
- **Croston's method** and its variants (SBA, TSB) are designed for intermittent demand, though they typically underperform ML approaches on lumpy series.
- **CatBoost with zero-inflation features** (zero_rate, ADI as model features) is likely the best approach for the full portfolio.
- **Prophet** will work well for the small Smooth/AX segment but will struggle with Lumpy/CZ series.

---

## ABC-XYZ Inventory Segmentation

### Portfolio Matrix (108 Products)

| Segment | Count | Description |
|---|---|---|
| AX | 29 | High value, high predictability — priority forecast targets |
| AY | 11 | High value, medium predictability |
| BX | 15 | Medium value, high predictability |
| BY | 16 | Medium value, medium predictability |
| BZ | 3 | Medium value, low predictability |
| CX | 17 | Low value, high predictability |
| CY | 16 | Low value, medium predictability |
| CZ | 1 | Low value, low predictability |

**Key segment observations:**

- **AX (29 products):** These are the highest-priority items for inventory and forecast investment. High revenue + high predictability means ML models will deliver the most value here. Prioritise accuracy improvements on this segment.
- **AY (11 products):** High value but moderate variability. Time-series models with uncertainty quantification (e.g., Prophet with uncertainty intervals, CatBoost quantile regression) are appropriate.
- **CZ (1 product):** Only one product falls into the worst segment. A simple min-max reorder policy is likely more cost-effective than a complex forecast model for this SKU.
- **BZ/CZ combined (4 products):** Low-volume, unpredictable items. Consider whether individual forecasts are justified versus a pooled approach.

The XYZ breakdown (61 X, 43 Y, 4 Z) confirms that most products show moderate-to-high weekly demand regularity despite daily-level intermittency — weekly or even bi-weekly forecasting granularity may outperform daily models for many series.

---

## Weather and Inventory Observations

> **Methodological note:** `Inventory` and `Stockout_Flag` are simulated fields. Temperature and rainfall are obtained through Open-Meteo or a synthetic seasonal fallback. The exact source of the cached weather values is unverified. Weather values are not linked to actual retail transactions. All correlations are descriptive of the adapted dataset and do not establish real-world causal relationships.

### Temperature

- Temperature ranges from approximately 5°C to 42°C across 9 Indian cities and 5 years.
- Observed temperature × units_sold correlation: weak to moderate (by design — weather is not a primary driver in the M5 source data).
- Temperature decile charts show non-linear effects that are category-specific: Home & Household and Toys & Hobbies show moderate demand variation across temperature bands.

### Stockout Rate

Stockout rates by category (from simulated `Stockout_Flag`):

- The simulated stockout rates provide a plausible inventory constraint layer.
- Category-level stockout variation describes simulated inventory outcomes and does not establish real-world retail behaviour.
- **For modelling:** Avoid using `Stockout_Flag` as a primary demand signal since it was not generated from observed demand-supply dynamics. It may be a useful input feature for supply-side modelling but should not be treated as an observed constraint in baseline demand forecasts.

---

## Seasonal-Naive Baseline Performance

### Metrics Summary
| Metric | Value | Interpretation |
|---|---|---|
| **WMAPE** | **109.52%** | Total absolute forecast error is 109.52% of total actual demand |
| **MAE** | **1.163 units** | Average absolute prediction error per observation |
| **RMSE** | **2.314 units** | Gives greater weight to larger prediction errors |
| **Bias** | **+6.89%** | Aggregate demand is overpredicted by 6.89% |
| Test observations | 64,800 | 1,080 series × 60 days |
| Cutoff date | 2016-03-23 | Final date before the test period |
| Test period | 2016-03-24 to 2016-05-22 | 60-day forecast horizon |
**Baseline methodology:** For each Store×Product series, the seasonal-naive baseline repeats the final seven pre-cutoff days of observed demand cyclically across the 60-day forecast horizon (i.e. the same weekday from the last training week is used as the prediction for every corresponding weekday in the test period). Missing historical values are replaced with zero. No actual demand values from the test period are used to generate predictions.

### Segmented Baseline (WMAPE by Category)

| Category | WMAPE |
|---|---|
| Grocery & Food | 101.99% |
| Home & Household | 106.39% |
| Toys & Hobbies | **126.54%** |

Toys & Hobbies is the most difficult category to forecast with this baseline — it has the highest zero-rate and most lumpy demand patterns.

### Baseline Comparison: Seasonal-Naive vs Trailing 28-Day Mean

To establish robust benchmarking floors, a second non-parametric baseline was evaluated on the exact same 60-day held-out test window (`2016-03-24` to `2016-05-22`, 64,800 test observations) using strictly pre-cutoff training observations. For each Store×Product series, the **Trailing 28-Day Mean Baseline** computes the average daily demand across the 28 days immediately preceding the cutoff date (`2016-02-25` to `2016-03-23`) and projects that constant expectation across all 60 test days.

| Metric | Seasonal-Naive (Lag-7) | Trailing 28-Day Mean | Difference | Interpretation |
|---|---|---|---|---|
| **WMAPE** | **109.52%** | **86.19%** | **−23.33 pp** | Trailing mean substantially lowers demand-weighted relative error |
| **MAE** | **1.163 units** | **0.915 units** | **−0.248 units** | Average absolute per-series error drops below 1 unit |
| **RMSE** | **2.314 units** | **1.653 units** | **−0.661 units** | Large error spikes are significantly mitigated by smoothing |
| **Bias** | **+6.89%** | **−1.72%** | **−8.61 pp** | Systematic over-prediction shifts to slight, near-zero under-prediction |
| **Test Observations** | 64,800 | 64,800 | 0 | Identical held-out evaluation sample (1,080 series × 60 days) |
| **Cutoff Date** | 2016-03-23 | 2016-03-23 | 0 | Strictly aligned cutoff; zero test-period leakage |
| **History Used** | Final 7 pre-cutoff days | Final 28 pre-cutoff days | +21 days | 4 weeks of pre-cutoff empirical observations |

#### Analytical Insights on Baseline Differences
1. **Zero-Inflation Penalty:** In intermittent demand (>75% zero-sales days), the seasonal-naive model repeatedly carries forward positive spikes from the previous week onto zero-sales days, creating errors equal to the spike magnitude.
2. **Variance Reduction via Averaging:** By averaging across 28 days of history, the trailing mean produces stable baseline predictions that avoid the large penalty swings of carrying forward single-day demand spikes onto zero-sales days.
3. **Dual-Baseline Benchmark Gate:** Planned future machine learning models (Prophet, CatBoost, LSTM) should be evaluated against **both** baselines, with the **Trailing 28-Day Mean (86.19% WMAPE)** serving as the stronger benchmark to beat.

### Why WMAPE Exceeds 100%

A WMAPE above 100% is mathematically possible when the model systematically over-predicts and actual demand is very low. For highly intermittent series:

- Many actual observations are **zero** (no sales on that day).
- The seasonal-naive model repeats values from the **same weekday of the final pre-cutoff week** across the horizon (rather than a rolling previous week) — often a non-zero value.
- Absolute error = predicted non-zero value; actual = 0 → error exceeds the actual.
- The WMAPE sum of these errors, divided by the small total actual demand, produces values > 1.

The low MAE (1.163 units) highlights that absolute errors are small in magnitude, but the WMAPE metric is amplified by low actual demand denominators.

### Honest Limitations of This Baseline

1. The seasonal-naive forecast repeats demand from the corresponding weekday of the final pre-cutoff week throughout the test horizon, rather than updating from a rolling previous week. A lag=52-week variant (repeating the corresponding week from the prior year) could capture annual seasonality, but requires sufficient historical depth per series and has not been benchmarked here — whether it would improve on the lag=7 result is unproven for this dataset.
2. This baseline makes no use of promotional, weather, holiday, or store features — all of which are available in the feature set.
3. The 109.52% WMAPE is a **benchmark for future out-of-sample evaluation**, not a ceiling. Models should be evaluated against it on the same held-out test window.

---

## Planned Modelling Recommendations

Based on EDA findings, the following model development priorities are planned for Days 7–10:

### Planned Model Selection by Segment

| Segment | Planned Model | Rationale |
|---|---|---|
| AX / AY (Smooth/Erratic) | **Prophet (Planned)** | Strong seasonal patterns + uncertainty intervals |
| BX / AY (Intermittent, medium value) | **CatBoost (Planned)** | Handles zero-inflation; benefits from rich features |
| All (ensemble) | **CatBoost (Planned primary)** | Best breadth across intermittent portfolio |
| High-volume AX series | **LSTM (Planned)** | Long-range pattern memory for top-30 series |

### Planned Essential Features for Model Development

Based on EDA signal strength:

1. **Day-of-week** (Saturday/Sunday uplift: +12–28% — high signal)
2. **Discount depth** (continuous, not binary — gradient confirmed in EDA)
3. **Festival calendar features** (is_festival_window, days_to_nearest_festival)
4. **Product zero_rate / ADI** (demand pattern type as model feature)
5. **Store_ID** (30 percentage point WMAPE spread between stores)
6. **Category** (clear between-category error differences)
7. **Week-of-year** (annual seasonal pattern from festival injection)
8. **Lag features** (1-week, 4-week rolling means)

### Planned Target Metrics for Model Benchmarking

| Metric | Seasonal-Naive Baseline | Trailing 28-Day Mean Baseline (Stronger) | Planned Target (acceptable) | Planned Target (good) |
|---|---|---|---|---|
| WMAPE | 109.52% | 86.19% | < 80% | < 70% |
| MAE | 1.163 units | 0.915 units | < 0.90 units | < 0.75 units |
| Bias | +6.89% | −1.72% | ±5% | ±2% |

---

## Limitations and Next Steps

### Current Limitations

1. **Data provenance:** All findings are on adapted benchmark data. Business decisions should not be based on these results without validation on real transactional data.
2. **Store geography:** The 10 stores are not geo-coded to real Indian cities, so weather linkage is approximate.
3. **Promotional calendar absent:** Uplift analysis is confounded by lack of an independent promotion schedule.
4. **No external demand signals:** Competitor pricing, macroeconomic indicators, and social trends are not modelled.
5. **Static product catalogue:** No product lifecycle, new product launches, or catalogue exits are modelled (the 108 SKUs are fixed throughout).

### Next Steps (Day 6+)

| Day | Task |
|---|---|
| Day 6 | Feature engineering: lag features, rolling statistics, calendar encodings, festival distance features |
| Day 7 | Prophet model — AX/AY segment; hyperparameter tuning; evaluation vs baseline |
| Day 8 | LSTM model — top-30 high-volume series; sequence modelling |
| Day 9 | CatBoost model — full portfolio; SHAP feature importance |
| Day 10 | Ensemble evaluation, final metrics report, model selection recommendation |

---

*Report generated by Day 5 EDA pipeline. Numerical values sourced from `data/processed/eda/*.parquet` output files. Do not modify without re-running `scripts/run_eda.py` to regenerate source data.*

## Day 6 inventory correction

Corrected closing stockout rates:

- Grocery & Food: 1.96%
- Home & Household: 1.34%
- Toys & Hobbies: 1.08%
- Overall: 1.46%

There are 9,796 potentially censored observations and 609 dormant store-SKU series across 91 products. Inventory and store attributes are synthetic. Weather provenance remains unverified.

All 11 EDA summary tables and both forecasting baselines were independently verified after the correction.
