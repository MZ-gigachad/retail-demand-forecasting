# Feature Catalog

Generated from the current feature registry.

## 1. Conventions

- lag_k at horizon h uses y[t - k - (h - 1)].
- Historical rolling statistics use a shift of h days.
- Development horizons: 7, 14 and 30 days.
- Development fit cutoff: 2015-05-21.
- Direct-model serving buckets: 1-7, 8-14, 15-30.

## 2. Availability classes

| Class | Meaning | Features |
|---|---|---:|
| K | Known in advance | 33 |
| H | Horizon-shifted history | 27 |
| P | Conditional planned inputs | 10 |
| S | Static attributes | 9 |

Planned inputs are excluded from default deployable sets.

## 3. Forbidden columns

- `Dormant_Flag`
- `Inventory`
- `Inventory_Imputed`
- `Negative_Fixed`
- `Outlier_Capped`
- `Possible_Censored`
- `Price_Imputed`
- `Promotion_Recomputed`
- `Rainfall_mm`
- `Revenue`
- `Row_Created`
- `Shortfall`
- `Stockout_Flag`
- `Temp_Imputed`
- `Temperature`
- `Units_Imputed`
- `Units_Sold`
- `Units_Sold_Original`
- `Units_Sold_Raw`

## 4. Feature groups

| Group | Count |
|---|---:|
| business | 11 |
| external | 4 |
| holiday | 11 |
| inventory | 4 |
| lag | 7 |
| rolling | 13 |
| static | 9 |
| time | 20 |

## 5. Registered features

| Feature | Group | Class | Horizon-shifted | Warm-up days | Models | Description |
|---|---|---|---|---:|---|---|
| `day` | time | K | False | 0 | prophet, lstm, catboost | Calendar day of month. |
| `week` | time | K | False | 0 | prophet, lstm, catboost | ISO week of year. |
| `month` | time | K | False | 0 | prophet, lstm, catboost | Calendar month. |
| `quarter` | time | K | False | 0 | prophet, lstm, catboost | Calendar quarter. |
| `year` | time | K | False | 0 | prophet, lstm | Calendar year. |
| `day_of_week` | time | K | False | 0 | prophet, lstm, catboost | Monday zero through Sunday six. |
| `day_of_year` | time | K | False | 0 | prophet, lstm, catboost | Calendar day of year. |
| `week_of_month` | time | K | False | 0 | prophet, lstm, catboost | Seven-day block within month. |
| `is_weekend` | time | K | False | 0 | prophet, lstm, catboost | Saturday or Sunday indicator. |
| `is_month_start` | time | K | False | 0 | prophet, lstm, catboost | First calendar day of month. |
| `is_month_end` | time | K | False | 0 | prophet, lstm, catboost | Last calendar day of month. |
| `days_in_month` | time | K | False | 0 | prophet, lstm, catboost | Number of days in calendar month. |
| `dow_sin` | time | K | False | 0 | prophet, lstm, catboost | Sine encoding of dow cycle. |
| `dow_cos` | time | K | False | 0 | prophet, lstm, catboost | Cosine encoding of dow cycle. |
| `month_sin` | time | K | False | 0 | prophet, lstm, catboost | Sine encoding of month cycle. |
| `month_cos` | time | K | False | 0 | prophet, lstm, catboost | Cosine encoding of month cycle. |
| `doy_sin` | time | K | False | 0 | prophet, lstm, catboost | Sine encoding of doy cycle. |
| `doy_cos` | time | K | False | 0 | prophet, lstm, catboost | Cosine encoding of doy cycle. |
| `series_age_days` | time | K | False | 0 | prophet, lstm, catboost | Days since known series launch. |
| `trend_index` | time | K | False | 0 | prophet, lstm | Days since fixed global start date. |
| `holiday` | holiday | K | False | 0 | prophet, lstm, catboost | Public holiday or festival indicator. |
| `festival_window` | holiday | K | False | 0 | prophet, lstm, catboost | Original pre-festival window flag. |
| `special_day` | holiday | K | False | 0 | lstm, catboost | Grouped special holiday name. |
| `festival_name_grp` | holiday | K | False | 0 | lstm, catboost | Normalized festival window name. |
| `days_to_next_holiday` | holiday | K | False | 0 | prophet, lstm, catboost | Capped days to next holiday. |
| `days_since_last_holiday` | holiday | K | False | 0 | prophet, lstm, catboost | Capped days since holiday. |
| `days_to_next_festival` | holiday | K | False | 0 | prophet, lstm, catboost | Capped days to next major festival. |
| `days_since_last_festival` | holiday | K | False | 0 | prophet, lstm, catboost | Capped days since major festival. |
| `holiday_in_next_7` | holiday | K | False | 0 | prophet, lstm, catboost | Holiday count in next seven days. |
| `holiday_in_prev_7` | holiday | K | False | 0 | prophet, lstm, catboost | Holiday count in previous seven days. |
| `is_christmas_day` | holiday | K | False | 0 | prophet, lstm, catboost | December 25 indicator. |
| `lag_1` | lag | H | True | 7 | catboost, lstm | Units sold 7 days earlier. |
| `lag_7` | lag | H | True | 13 | catboost, lstm | Units sold 13 days earlier. |
| `lag_14` | lag | H | True | 20 | catboost, lstm | Units sold 20 days earlier. |
| `lag_21` | lag | H | True | 27 | catboost, lstm | Units sold 27 days earlier. |
| `lag_28` | lag | H | True | 34 | catboost, lstm | Units sold 34 days earlier. |
| `same_dow_mean_4w` | lag | H | True | 34 | catboost, lstm | Mean of four horizon-shifted weekly lags. Weekday alignment depends on offset. |
| `same_dow_nonzero_4w` | lag | H | True | 34 | catboost, lstm | Count of positive sales among four horizon-shifted weekly lags. |
| `rolling_mean_7` | rolling | H | True | 13 | catboost, lstm | Mean demand over 7 observable days. |
| `rolling_mean_14` | rolling | H | True | 20 | catboost, lstm | Mean demand over 14 observable days. |
| `rolling_mean_28` | rolling | H | True | 34 | catboost, lstm | Mean demand over 28 observable days. |
| `rolling_std_7` | rolling | H | True | 13 | catboost, lstm | Sample standard deviation over 7 observable days. |
| `rolling_std_28` | rolling | H | True | 34 | catboost, lstm | Sample standard deviation over 28 observable days. |
| `rolling_max_28` | rolling | H | True | 34 | catboost, lstm | Maximum demand over 28 observable days. |
| `rolling_nonzero_share_28` | rolling | H | True | 34 | catboost, lstm | Share of positive sales over 28 observable days. |
| `rolling_cv_28` | rolling | H | True | 34 | catboost, lstm | Relative variability of observable 28-day demand. |
| `mean_ratio_7_28` | rolling | H | True | 34 | catboost, lstm | Ratio of observable 7-day to 28-day mean demand. |
| `ewm_0_1` | rolling | H | True | 7 | catboost, lstm | Historical exponentially weighted mean, alpha=0.1. |
| `ewm_0_3` | rolling | H | True | 7 | catboost, lstm | Historical exponentially weighted mean, alpha=0.3. |
| `series_mean_to_date` | rolling | H | True | 7 | catboost, lstm | Mean of all observable historical sales. |
| `days_since_last_sale` | rolling | H | True | 7 | catboost, lstm | Days from target date to last positive sale known at cutoff. Missing until first observable positive sale. |
| `price` | business | P | False | 0 | catboost, lstm | Selling price on target date. |
| `regular_price` | business | P | False | 0 | catboost, lstm | Reference selling price on target date. |
| `discount_pct` | business | P | False | 0 | catboost, lstm | Discount fraction on target date. |
| `price_ratio` | business | P | False | 0 | catboost, lstm | Selling price divided by reference price. |
| `price_change_7d` | business | P | False | 7 | catboost, lstm | Relative price change compared with seven days earlier. |
| `promotion` | business | P | False | 0 | catboost, lstm | Promotion flag on target date. |
| `promo_days_since_last` | business | P | False | 0 | catboost, lstm | Capped days since last promotion, zero on promotion days. |
| `promo_run_length` | business | P | False | 0 | catboost, lstm | Consecutive promotion days through target date. |
| `promo_next_7` | business | P | False | 0 | catboost, lstm | Promotion count over next seven planned days, excluding today. |
| `promo_share_28` | business | H | True | 34 | catboost, lstm | Share of promotion days in last 28 observable days. |
| `inv_lag_1` | inventory | H | True | 7 | catboost, lstm | Closing inventory at the historical cutoff. |
| `stockout_lag_1` | inventory | H | True | 7 | catboost, lstm | Stockout status at the historical cutoff. |
| `days_of_cover_lag` | inventory | H | True | 13 | catboost, lstm | Lagged inventory divided by positive historical seven-day mean demand; undefined for zero demand. |
| `stockout_rate_28` | inventory | H | True | 34 | catboost, lstm | Stockout share over the last 28 observable days. |
| `store_id` | static | S | False | 0 | catboost, lstm | Store identifier. |
| `product_id` | static | S | False | 0 | catboost, lstm | Product identifier. |
| `category` | static | S | False | 0 | catboost, lstm | Product master attribute: Category. |
| `department` | static | S | False | 0 | catboost, lstm | Product master attribute: Department. |
| `city` | static | S | False | 0 | catboost, lstm | Store master attribute: City. |
| `store_type` | static | S | False | 0 | catboost, lstm | Store master attribute: Store_Type. |
| `size_sqft` | static | S | False | 0 | catboost, lstm | Store floor area in square feet. |
| `base_price` | static | S | False | 0 | catboost, lstm | Frozen product median price fitted on training data. |
| `price_tier` | static | S | False | 0 | catboost, lstm | Category-wise quartile of fitted reference prices. |
| `price_vs_base` | business | P | False | 0 | catboost, lstm | Planned selling price divided by fitted base price. |
| `temp_normal` | external | K | False | 0 | prophet, lstm, catboost | Training-fitted seasonal city temperature normal |
| `rain_normal_7d` | external | K | False | 0 | prophet, lstm, catboost | Training-fitted seven-day seasonal rainfall total |
| `temp_anomaly_lag` | external | H | True | 7 | lstm, catboost | Temperature anomaly observed by forecast origin |
| `rain_7d_lag` | external | H | True | 13 | lstm, catboost | Seven-day observed rainfall ending at forecast origin |

## 6. Default model feature sets

### catboost_full

Registered features: 67

- `day`
- `week`
- `month`
- `quarter`
- `day_of_week`
- `day_of_year`
- `week_of_month`
- `is_weekend`
- `is_month_start`
- `is_month_end`
- `days_in_month`
- `dow_sin`
- `dow_cos`
- `month_sin`
- `month_cos`
- `doy_sin`
- `doy_cos`
- `series_age_days`
- `holiday`
- `festival_window`
- `special_day`
- `festival_name_grp`
- `days_to_next_holiday`
- `days_since_last_holiday`
- `days_to_next_festival`
- `days_since_last_festival`
- `holiday_in_next_7`
- `holiday_in_prev_7`
- `is_christmas_day`
- `lag_1`
- `lag_7`
- `lag_14`
- `lag_21`
- `lag_28`
- `same_dow_mean_4w`
- `same_dow_nonzero_4w`
- `rolling_mean_7`
- `rolling_mean_14`
- `rolling_mean_28`
- `rolling_std_7`
- `rolling_std_28`
- `rolling_max_28`
- `rolling_nonzero_share_28`
- `rolling_cv_28`
- `mean_ratio_7_28`
- `ewm_0_1`
- `ewm_0_3`
- `series_mean_to_date`
- `days_since_last_sale`
- `promo_share_28`
- `inv_lag_1`
- `stockout_lag_1`
- `days_of_cover_lag`
- `stockout_rate_28`
- `store_id`
- `product_id`
- `category`
- `department`
- `city`
- `store_type`
- `size_sqft`
- `base_price`
- `price_tier`
- `temp_normal`
- `rain_normal_7d`
- `temp_anomaly_lag`
- `rain_7d_lag`

### catboost_lean

Registered features: 25

- `store_id`
- `product_id`
- `category`
- `store_type`
- `day_of_week`
- `month`
- `is_weekend`
- `holiday`
- `festival_window`
- `series_age_days`
- `lag_1`
- `lag_7`
- `lag_14`
- `lag_28`
- `rolling_mean_7`
- `rolling_mean_28`
- `rolling_std_28`
- `rolling_nonzero_share_28`
- `days_since_last_sale`
- `promo_share_28`
- `inv_lag_1`
- `stockout_rate_28`
- `price_tier`
- `temp_normal`
- `rain_normal_7d`

### lstm_covariates

Registered features: 69

- `day`
- `week`
- `month`
- `quarter`
- `year`
- `day_of_week`
- `day_of_year`
- `week_of_month`
- `is_weekend`
- `is_month_start`
- `is_month_end`
- `days_in_month`
- `dow_sin`
- `dow_cos`
- `month_sin`
- `month_cos`
- `doy_sin`
- `doy_cos`
- `series_age_days`
- `trend_index`
- `holiday`
- `festival_window`
- `special_day`
- `festival_name_grp`
- `days_to_next_holiday`
- `days_since_last_holiday`
- `days_to_next_festival`
- `days_since_last_festival`
- `holiday_in_next_7`
- `holiday_in_prev_7`
- `is_christmas_day`
- `lag_1`
- `lag_7`
- `lag_14`
- `lag_21`
- `lag_28`
- `same_dow_mean_4w`
- `same_dow_nonzero_4w`
- `rolling_mean_7`
- `rolling_mean_14`
- `rolling_mean_28`
- `rolling_std_7`
- `rolling_std_28`
- `rolling_max_28`
- `rolling_nonzero_share_28`
- `rolling_cv_28`
- `mean_ratio_7_28`
- `ewm_0_1`
- `ewm_0_3`
- `series_mean_to_date`
- `days_since_last_sale`
- `promo_share_28`
- `inv_lag_1`
- `stockout_lag_1`
- `days_of_cover_lag`
- `stockout_rate_28`
- `store_id`
- `product_id`
- `category`
- `department`
- `city`
- `store_type`
- `size_sqft`
- `base_price`
- `price_tier`
- `temp_normal`
- `rain_normal_7d`
- `temp_anomaly_lag`
- `rain_7d_lag`

### prophet_regressors

Registered features: 31

- `day`
- `week`
- `month`
- `quarter`
- `year`
- `day_of_week`
- `day_of_year`
- `week_of_month`
- `is_weekend`
- `is_month_start`
- `is_month_end`
- `days_in_month`
- `dow_sin`
- `dow_cos`
- `month_sin`
- `month_cos`
- `doy_sin`
- `doy_cos`
- `series_age_days`
- `trend_index`
- `holiday`
- `festival_window`
- `days_to_next_holiday`
- `days_since_last_holiday`
- `days_to_next_festival`
- `days_since_last_festival`
- `holiday_in_next_7`
- `holiday_in_prev_7`
- `is_christmas_day`
- `temp_normal`
- `rain_normal_7d`

## 7. Model-specific implementation notes

- CatBoost uses horizon-specific tabular feature sets.
- LSTM currently consumes six calendar covariates, one scaled historical target and four static codes.
- The registry LSTM set is a candidate feature inventory, not the current LSTM tensor schema.
- Prophet uses native holidays by default; external regressors require verified availability.
- The registry Prophet set is a candidate inventory, not a claim that all regressors are used.
- See docs/datasets.md for actual dataset layouts.

## 8. Leakage controls

- Fitted preprocessing uses training observations only.
- Unknown categorical values use a reserved encoding.
- Unverified future plans are excluded by default.
- Historical features are horizon-shifted.
- Sampled serving parity and perturbation checks passed.
- See reports/leakage_report.md for scope and limitations.
