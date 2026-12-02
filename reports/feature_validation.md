# Day 6 - Feature Validation Report

## Dataset validation

| Horizon | Rows | Columns | Features | Size MB |
|---|---:|---:|---:|---:|
| 1 | 1,669,875 | 111 | 79 | 62.88 |
| 7 | 1,669,875 | 111 | 79 | 62.66 |

## Feature availability

- K: 33
- H: 27
- P: 10
- S: 9

## Horizon 1 diagnostics

- Constant or all-missing features: None
- Features containing missing values: 29
- Highly correlated training feature pairs: 20

### Missing values

| Feature | Missing % | After warm-up |
|---|---:|---:|
| days_of_cover_lag | 26.2636 | 431,010 |
| lag_28 | 1.8109 | 0 |
| same_dow_nonzero_4w | 1.8109 | 0 |
| mean_ratio_7_28 | 1.8109 | 0 |
| promo_share_28 | 1.8109 | 0 |
| stockout_rate_28 | 1.8109 | 0 |
| rolling_cv_28 | 1.8109 | 0 |
| rolling_max_28 | 1.8109 | 0 |
| rolling_nonzero_share_28 | 1.8109 | 0 |
| rolling_mean_28 | 1.8109 | 0 |
| same_dow_mean_4w | 1.8109 | 0 |
| rolling_std_28 | 1.8109 | 0 |
| lag_21 | 1.3582 | 0 |
| lag_14 | 0.9055 | 0 |
| rolling_mean_14 | 0.9055 | 0 |
| price_change_7d | 0.4527 | 0 |
| rolling_std_7 | 0.4527 | 0 |
| lag_7 | 0.4527 | 0 |
| promo_next_7 | 0.4527 | 7,560 |
| rolling_mean_7 | 0.4527 | 0 |
| days_since_last_sale | 0.2112 | 2,446 |
| rain_7d_lag | 0.1597 | 0 |
| inv_lag_1 | 0.0647 | 0 |
| series_mean_to_date | 0.0647 | 0 |
| ewm_0_3 | 0.0647 | 0 |
| ewm_0_1 | 0.0647 | 0 |
| lag_1 | 0.0647 | 0 |
| stockout_lag_1 | 0.0647 | 0 |
| temp_anomaly_lag | 0.0228 | 0 |
| day | 0.0000 | 0 |
| week | 0.0000 | 0 |
| month_sin | 0.0000 | 0 |
| dow_cos | 0.0000 | 0 |
| dow_sin | 0.0000 | 0 |
| days_in_month | 0.0000 | 0 |
| is_month_end | 0.0000 | 0 |
| is_month_start | 0.0000 | 0 |
| is_weekend | 0.0000 | 0 |
| week_of_month | 0.0000 | 0 |
| day_of_year | 0.0000 | 0 |
| day_of_week | 0.0000 | 0 |
| year | 0.0000 | 0 |
| quarter | 0.0000 | 0 |
| month | 0.0000 | 0 |
| is_christmas_day | 0.0000 | 0 |
| holiday_in_next_7 | 0.0000 | 0 |
| holiday_in_prev_7 | 0.0000 | 0 |
| month_cos | 0.0000 | 0 |
| doy_sin | 0.0000 | 0 |
| doy_cos | 0.0000 | 0 |
| series_age_days | 0.0000 | 0 |
| trend_index | 0.0000 | 0 |
| holiday | 0.0000 | 0 |
| festival_window | 0.0000 | 0 |
| special_day | 0.0000 | 0 |
| festival_name_grp | 0.0000 | 0 |
| days_to_next_holiday | 0.0000 | 0 |
| days_since_last_holiday | 0.0000 | 0 |
| days_to_next_festival | 0.0000 | 0 |
| days_since_last_festival | 0.0000 | 0 |
| discount_pct | 0.0000 | 0 |
| regular_price | 0.0000 | 0 |
| price | 0.0000 | 0 |
| promo_days_since_last | 0.0000 | 0 |
| promotion | 0.0000 | 0 |
| promo_run_length | 0.0000 | 0 |
| price_ratio | 0.0000 | 0 |
| category | 0.0000 | 0 |
| department | 0.0000 | 0 |
| store_id | 0.0000 | 0 |
| product_id | 0.0000 | 0 |
| store_type | 0.0000 | 0 |
| city | 0.0000 | 0 |
| size_sqft | 0.0000 | 0 |
| base_price | 0.0000 | 0 |
| price_vs_base | 0.0000 | 0 |
| price_tier | 0.0000 | 0 |
| rain_normal_7d | 0.0000 | 0 |
| temp_normal | 0.0000 | 0 |

### Top training target associations

- ewm_0_1: 0.6367
- rolling_mean_14: 0.6360
- rolling_mean_28: 0.6342
- rolling_nonzero_share_28: 0.6297
- rolling_mean_7: 0.6256
- ewm_0_3: 0.6254
- rolling_std_28: 0.6093
- rolling_max_28: 0.5964
- rolling_std_7: 0.5902
- same_dow_mean_4w: 0.5806

## Horizon 7 diagnostics

- Constant or all-missing features: None
- Features containing missing values: 29
- Highly correlated training feature pairs: 20

### Missing values

| Feature | Missing % | After warm-up |
|---|---:|---:|
| days_of_cover_lag | 26.5934 | 430,037 |
| lag_28 | 2.1990 | 0 |
| same_dow_nonzero_4w | 2.1990 | 0 |
| mean_ratio_7_28 | 2.1990 | 0 |
| promo_share_28 | 2.1990 | 0 |
| stockout_rate_28 | 2.1990 | 0 |
| rolling_cv_28 | 2.1990 | 0 |
| rolling_max_28 | 2.1990 | 0 |
| rolling_nonzero_share_28 | 2.1990 | 0 |
| rolling_mean_28 | 2.1990 | 0 |
| same_dow_mean_4w | 2.1990 | 0 |
| rolling_std_28 | 2.1990 | 0 |
| lag_21 | 1.7462 | 0 |
| lag_14 | 1.2935 | 0 |
| rolling_mean_14 | 1.2935 | 0 |
| lag_7 | 0.8408 | 0 |
| rolling_std_7 | 0.8408 | 0 |
| rolling_mean_7 | 0.8408 | 0 |
| days_since_last_sale | 0.5992 | 2,446 |
| ewm_0_1 | 0.4527 | 0 |
| ewm_0_3 | 0.4527 | 0 |
| promo_next_7 | 0.4527 | 7,560 |
| inv_lag_1 | 0.4527 | 0 |
| series_mean_to_date | 0.4527 | 0 |
| price_change_7d | 0.4527 | 0 |
| lag_1 | 0.4527 | 0 |
| stockout_lag_1 | 0.4527 | 0 |
| rain_7d_lag | 0.3081 | 0 |
| temp_anomaly_lag | 0.1597 | 0 |
| day | 0.0000 | 0 |
| week | 0.0000 | 0 |
| month_sin | 0.0000 | 0 |
| dow_cos | 0.0000 | 0 |
| dow_sin | 0.0000 | 0 |
| days_in_month | 0.0000 | 0 |
| is_month_end | 0.0000 | 0 |
| is_month_start | 0.0000 | 0 |
| is_weekend | 0.0000 | 0 |
| week_of_month | 0.0000 | 0 |
| day_of_year | 0.0000 | 0 |
| day_of_week | 0.0000 | 0 |
| year | 0.0000 | 0 |
| quarter | 0.0000 | 0 |
| month | 0.0000 | 0 |
| is_christmas_day | 0.0000 | 0 |
| holiday_in_next_7 | 0.0000 | 0 |
| holiday_in_prev_7 | 0.0000 | 0 |
| month_cos | 0.0000 | 0 |
| doy_sin | 0.0000 | 0 |
| doy_cos | 0.0000 | 0 |
| series_age_days | 0.0000 | 0 |
| trend_index | 0.0000 | 0 |
| holiday | 0.0000 | 0 |
| festival_window | 0.0000 | 0 |
| special_day | 0.0000 | 0 |
| festival_name_grp | 0.0000 | 0 |
| days_to_next_holiday | 0.0000 | 0 |
| days_since_last_holiday | 0.0000 | 0 |
| days_to_next_festival | 0.0000 | 0 |
| days_since_last_festival | 0.0000 | 0 |
| discount_pct | 0.0000 | 0 |
| regular_price | 0.0000 | 0 |
| price | 0.0000 | 0 |
| promo_days_since_last | 0.0000 | 0 |
| promotion | 0.0000 | 0 |
| promo_run_length | 0.0000 | 0 |
| price_ratio | 0.0000 | 0 |
| category | 0.0000 | 0 |
| department | 0.0000 | 0 |
| store_id | 0.0000 | 0 |
| product_id | 0.0000 | 0 |
| store_type | 0.0000 | 0 |
| city | 0.0000 | 0 |
| size_sqft | 0.0000 | 0 |
| base_price | 0.0000 | 0 |
| price_vs_base | 0.0000 | 0 |
| price_tier | 0.0000 | 0 |
| rain_normal_7d | 0.0000 | 0 |
| temp_normal | 0.0000 | 0 |

### Top training target associations

- ewm_0_1: 0.6186
- rolling_mean_28: 0.6186
- rolling_mean_14: 0.6174
- rolling_nonzero_share_28: 0.6116
- rolling_mean_7: 0.6032
- ewm_0_3: 0.6014
- rolling_std_28: 0.5962
- rolling_max_28: 0.5835
- rolling_std_7: 0.5706
- same_dow_mean_4w: 0.5618

## Leakage validation

- 51 feature-specific automated tests passed.
- Real-data sample: 546,784 rows.
- Perturbed observations: 1,080 rows.
- Historical features tested: 27.
- Known/static features tested: 42.
- Horizon 1 and horizon 30 perturbation checks passed.

## Decisions and limitations

- No automatic feature removal.
- Statistical diagnostics use 150 sampled series.
- Correlations use training-period observations only.
- Planned features excluded from default model sets.
- Missing values require model-specific preprocessing.
- Inventory is simulated; weather provenance unverified.
- Pandas future-frame dtype compatibility warning resolved; validated using 32,400 real-data future rows.
- Final model preprocessing deferred to Day 7.

## Final regression validation

- All 122 automated tests passed.
- FutureWarning treated as an error during testing.
- Real-data future frame: 32,400 rows validated.
- Future historical observations remain masked.
- CatBoost full: 67 features.
- CatBoost lean: 25 features.
- LSTM covariates: 69 features.
- Prophet regressors: 31 features.
- Horizon 1 and 7 metadata corrected.
- Existing feature dataset values preserved.
- EDA notebook refreshed successfully.
- No automatic feature removal.

## Task 14 - CatBoost smoke test

Exploratory validation only; not a final model result.

### Configuration

- Horizon: 7 days.
- Model: CatBoostRegressor.
- Loss: Poisson.
- Iterations: 300.
- Random seed: 42.
- Training rows: 1,540,275.
- Validation rows: 64,800.
- Default CatBoost features: 67.
- Planned features excluded.
- Training end: 2016-01-23.
- Validation: 2016-01-24 to 2016-03-23.
- Held-out test period not used.
- Runtime: 4.87 minutes.

### Validation metrics

| Metric | Seasonal naive | CatBoost |
|---|---:|---:|
| WMAPE | 99.34% | 84.20% |
| MAE | 1.0509 | 0.8907 |
| RMSE | 2.2179 | 1.6579 |
| Bias | -0.20% | -0.79% |

Relative WMAPE improvement: 15.24%.

The baseline uses sales from t-7 for each validation target.
Both methods use the same rolling seven-day evaluation window.

### Top 10 feature importance

| Feature | Importance (%) |
|---|---:|
| ewm_0_1 | 42.5373 |
| days_since_last_sale | 10.1011 |
| rolling_mean_28 | 9.4631 |
| rolling_mean_14 | 6.7789 |
| series_mean_to_date | 5.7309 |
| is_christmas_day | 4.0085 |
| product_id | 3.3411 |
| rolling_std_28 | 2.8184 |
| rolling_cv_28 | 2.7426 |
| ewm_0_3 | 2.1852 |

### Top 10 SHAP features

| Feature | Mean absolute SHAP |
|---|---:|
| ewm_0_1 | 0.399447 |
| rolling_mean_28 | 0.132663 |
| series_mean_to_date | 0.107323 |
| days_since_last_sale | 0.104342 |
| product_id | 0.100421 |
| rolling_mean_14 | 0.083015 |
| dow_sin | 0.037809 |
| days_of_cover_lag | 0.036261 |
| ewm_0_3 | 0.035739 |
| rolling_std_28 | 0.035347 |

Native CatBoost SHAP values were computed on
1,000 validation observations using seed 42.
SHAP additivity was verified on the raw model scale.

### Interpretation and limitations

- Moderate improvement over seasonal naive.
- Historical rolling and exponentially weighted features
  carry useful predictive signals.
- Days since last sale supports intermittent-demand modelling.
- EWM importance is concentrated but uses shifted history.
- Review Christmas effects during dedicated model development.
- No single feature exceeds the 50% diagnostic threshold.
- Importance and performance do not independently prove
  the absence of leakage.
- Absolute forecasting error remains high.
- No hyperparameter tuning or feature removal performed.
- Results are exploratory and must not be quoted as
  final model performance in the README.
- Final model training and evaluation are deferred.
