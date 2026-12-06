# Prophet - Model Notes

**Milestone:** Day 8 / Week 2
**Status:** Validation configuration frozen
**Frozen date:** 2026-12-06
**Independent test evaluation:** Pending Day 14

## 1. Purpose and role

Prophet provides an interpretable forecasting baseline
for the Retail Demand Forecasting and Inventory
Optimization Platform.

Its primary role is aggregate demand forecasting,
seasonality analysis and comparison against statistical
and machine-learning models.

It is not yet the selected production forecasting model.

## 2. Data and evaluation arenas

- Fixed cohort: 1,068 product-store series.
- Aggregate arena: 44 series.
- Selected individual arena: 40 series.
- Total directly forecasted series: 84.
- Aggregate levels: total, category, store and store-category.
- Validation period: 2015-05-22 to 2015-09-18.
- Four non-overlapping 30-day validation blocks.
- Original training cutoff: 2015-05-21.
- Primary scoring target: raw observed sales.
- Model training target: cleaned sales.
- Rolling candidate evaluation rows: 128,670.
- Fixed-cohort evaluation rows: 128,160.
- Selected individual evaluation rows: 4,800.
- Aggregate evaluation rows: 5,280.

The aggregate and individual arenas represent different
populations. Their WMAPE values must not be interpreted
as direct like-for-like comparisons.

### Basis-gap diagnostic

| protocol | level | group_dates | complete_group_dates | incomplete_group_dates | complete_share | full_units | missing_units | basis_gap_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rolling | category | 360 | 360 | 0 | 1.0 | 122717.0 | 0.0 | 0.0 |
| rolling | store | 1200 | 1200 | 0 | 1.0 | 122717.0 | 0.0 | 0.0 |
| rolling | store_category | 3600 | 3600 | 0 | 1.0 | 122717.0 | 0.0 | 0.0 |
| rolling | total | 120 | 120 | 0 | 1.0 | 122717.0 | 0.0 | 0.0 |
| legacy | category | 360 | 204 | 156 | 0.5667 | 122717.0 | 52798.0 | 43.0242 |
| legacy | store | 1200 | 680 | 520 | 0.5667 | 122717.0 | 52798.0 | 43.0242 |
| legacy | store_category | 3600 | 2040 | 1560 | 0.5667 | 122717.0 | 52798.0 | 43.0242 |
| legacy | total | 120 | 68 | 52 | 0.5667 | 122717.0 | 52798.0 | 43.0242 |

The rolling fixed-cohort basis has complete aggregate
coverage. The legacy basis has incomplete coverage.

CatBoost and LSTM comparison alignment remains pending.

## 3. Evaluation protocol

The common evaluation harness implements:

- Rolling-origin block construction.
- Lead-time and horizon-bucket assignment.
- Forecast and truth key validation.
- Matched evaluation rows.
- WMAPE, MAE, RMSE and bias.
- Segmented evaluation.
- Thirty-day demand totals.
- Aggregate evaluation and baseline skill.
- Experiment tracking.
- Guarded held-out test scoring.

WMAPE is stored as a fraction in standard metric
outputs and converted to percentages for presentation.

Bias is mean forecast minus actual demand.

The test guard protects the evaluation harness; it is
not a filesystem-level access restriction.

## 4. Frozen configuration

```yaml
prophet:
  status: frozen_validation_configuration
  frozen_date: '2026-12-06'
  seed: 42
  primary_variant: calendar_only
  regressors: []
  use_holidays: true
  common:
    growth: linear
    weekly_seasonality: true
    daily_seasonality: false
    seasonality_mode: additive
    changepoint_range: 0.8
    interval_width: 0.9
    uncertainty_samples: 1000
  aggregate:
    candidate: raw_grid_winner
    yearly_seasonality: 15
    changepoint_prior_scale: 0.05
    seasonality_prior_scale: 1
    holidays_prior_scale: 10
  series:
    candidate: regularized_grid_winner
    yearly_seasonality: 5
    min_history_days_for_yearly: 730
    changepoint_prior_scale: 0.01
    seasonality_prior_scale: 1
    holidays_prior_scale: 1
  evaluation:
    selection_split: val
    validation_blocks: 4
    block_days: 30
    variants:
    - best_refit
    - best_norefit
    test_scoring_enabled: false
    intervals_calibrated: false
    evidence_experiment_ids:
    - 11dd42c5d4a74299a2c25f541a391f25
    - 7df262984bd64ee8a5a33e75bc5f4c16
    - 6ffe087680e74179b8b73c92dc43b308
    - 2a732d9568054bf9b884b7786f714b9d
    - 4a4c2703df6342ca9e1ac693b7bee8cc
    - 2995c5b4c06844a98381200f2fa788d8
    - 122c5fd7fce74b54be7b770cad249f62
    - 78809bf0c8f84934b5ef0c865ca2d84d
    - 2af87e8367c645c5a387664337ba29ea
    - 74724ed73d7246b78d1b2d65b4d0376d
```

Separate configurations are selected for aggregate
and individual arenas. There is no per-series tuning.

The primary model uses native holidays and calendar
seasonality without realized future external regressors.

## 5. Structural variant experiments

| variant | conditional | selection_score | MAE | abs_bias |
| --- | --- | --- | --- | --- |
| V8b | False | 0.1616 | 39.1019 | 2.978 |
| V3 | False | 0.1628 | 40.6134 | 2.664 |
| V5 | False | 0.1651 | 40.2075 | 0.7967 |
| V4 | False | 0.1656 | 41.1878 | 1.8309 |
| V8a | False | 0.1659 | 41.4297 | 2.6025 |
| V7 | False | 0.1674 | 41.8232 | 1.6641 |
| V6 | False | 0.1676 | 41.824 | 1.6786 |
| V1 | True | 0.1706 | 43.3861 | 4.2952 |
| V2 | True | 0.1726 | 44.0122 | 6.4157 |

Conditional promotion, price and assortment regressors
did not establish a stronger unconditional baseline.

Higher yearly Fourier order improved aggregate
validation performance.

Festival-window alternatives, multiplicative seasonality,
changepoint range changes and disabling yearly
seasonality were also investigated.

## 6. Hyperparameter tuning

### Mini-grid ranking

| variant | conditional | selection_score | MAE | abs_bias | selection_score_pct | selected | improvement_vs_reference_pct | changepoint_prior_scale | seasonality_prior_scale | holidays_prior_scale |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cps0.05_sps1_hps10 | False | 0.1078 | 65.0166 | 5.5364 | 10.7784 | False | 0.3078 | 0.05 | 1 | 10 |
| cps0.05_sps1_hps1 | False | 0.108 | 65.1186 | 5.6243 | 10.7968 | False | 0.1375 | 0.05 | 1 | 1 |
| cps0.05_sps10_hps1 | False | 0.108 | 65.1219 | 5.4223 | 10.8005 | False | 0.1035 | 0.05 | 10 | 1 |
| cps0.05_sps10_hps10 | False | 0.1081 | 65.175 | 5.798 | 10.8117 | False | 0.0 | 0.05 | 10 | 10 |
| cps0.1_sps10_hps1 | False | 0.1082 | 65.1797 | 10.731 | 10.818 | False | -0.059 | 0.1 | 10 | 1 |
| cps0.1_sps1_hps1 | False | 0.1082 | 65.1967 | 10.8454 | 10.8239 | False | -0.1132 | 0.1 | 1 | 1 |
| cps0.01_sps10_hps10 | False | 0.1083 | 66.6308 | 14.9335 | 10.8258 | False | -0.1313 | 0.01 | 10 | 10 |
| cps0.1_sps1_hps10 | False | 0.1083 | 65.2751 | 11.2071 | 10.8283 | False | -0.1544 | 0.1 | 1 | 10 |
| cps0.1_sps10_hps10 | False | 0.1084 | 65.3281 | 10.8935 | 10.8384 | False | -0.2474 | 0.1 | 10 | 10 |
| cps0.01_sps1_hps10 | False | 0.1084 | 66.749 | 15.4324 | 10.8438 | False | -0.2976 | 0.01 | 1 | 10 |
| cps0.01_sps1_hps1 | False | 0.1086 | 66.9082 | 14.5895 | 10.8603 | True | -0.4504 | 0.01 | 1 | 1 |
| cps0.01_sps10_hps1 | False | 0.1086 | 66.973 | 15.2068 | 10.8624 | False | -0.4694 | 0.01 | 10 | 1 |
| cps0.5_sps10_hps1 | False | 0.1131 | 68.9947 | 22.1907 | 11.3085 | False | -4.5953 | 0.5 | 10 | 1 |
| cps0.5_sps10_hps10 | False | 0.1131 | 69.0552 | 23.046 | 11.3115 | False | -4.623 | 0.5 | 10 | 10 |
| cps0.5_sps1_hps10 | False | 0.1133 | 69.1594 | 22.4249 | 11.3258 | False | -4.7553 | 0.5 | 1 | 10 |
| cps0.5_sps1_hps1 | False | 0.1133 | 69.2757 | 23.5902 | 11.3345 | False | -4.8363 | 0.5 | 1 | 1 |

### All-series confirmation

| variant | aggregate_WMAPE | aggregate_MAE | aggregate_abs_bias | series_WMAPE | series_MAE | series_abs_bias |
| --- | --- | --- | --- | --- | --- | --- |
| original_v8b | 0.1616 | 39.1019 | 2.978 | 0.7723 | 1.4693 | 0.1446 |
| raw_grid_winner | 0.1615 | 39.0251 | 2.8261 | 0.7717 | 1.4682 | 0.1417 |
| regularized_grid_winner | 0.1661 | 40.2245 | 7.7895 | 0.7373 | 1.4027 | 0.0902 |

The aggregate arena uses the raw grid winner.
The individual arena uses the regularized grid winner.

Task 9 completed 3,268 model fits across structural
comparison, mini-grid, confirmation and final comparison.

Selection is based on four validation blocks and
may not generalize to the independent test period.

## 7. Final validation results

All WMAPE percentage columns below use lower-is-better
interpretation.

| level | best_norefit | best_refit | refit_WMAPE_pct | norefit_WMAPE_pct | refit_improvement_pct | best_baseline | baseline_WMAPE | baseline_WMAPE_pct | refit_skill_pct | norefit_skill_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| category | 0.1334 | 0.1326 | 13.262 | 13.3439 | 0.614 | same_dow_mean_4w | 0.1327 | 13.2734 | 0.0861 | -0.5312 |
| series | 0.7493 | 0.7373 | 73.727 | 74.931 | 1.6068 | trailing_mean_28 | 0.6992 | 69.9237 | -5.4392 | -7.1612 |
| store | 0.1789 | 0.1671 | 16.7143 | 17.8891 | 6.5672 | same_dow_mean_4w | 0.1703 | 17.0349 | 1.8821 | -5.0143 |
| store_category | 0.2713 | 0.2633 | 26.3275 | 27.1307 | 2.9606 | same_dow_mean_4w | 0.261 | 26.1046 | -0.854 | -3.931 |
| total | 0.0821 | 0.0829 | 8.2948 | 8.2053 | -1.0898 | same_dow_mean_4w | 0.0969 | 9.6941 | 14.4345 | 15.357 |

### Results by validation block

| variant | level | block | MAE | RMSE | MAPE_nonzero | Bias | n | zero_share | WMAPE_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| best_norefit | category | 0 | 39.0355 | 48.2488 | 11.552 | -16.6643 | 90 | 0.0 | 11.5036 |
| best_norefit | category | 1 | 47.7415 | 57.7922 | 14.7308 | 10.5723 | 90 | 0.0 | 14.3115 |
| best_norefit | category | 2 | 36.85 | 45.7897 | 10.991 | -0.1852 | 90 | 0.0 | 10.7229 |
| best_norefit | category | 3 | 58.3204 | 77.0908 | 18.5018 | 23.7062 | 90 | 0.0 | 16.8097 |
| best_norefit | series | 0 | 1.3336 | 2.1243 | 63.5828 | -0.2114 | 1200 | 0.5067 | 75.9537 |
| best_norefit | series | 1 | 1.4177 | 2.3155 | 64.2951 | -0.1252 | 1200 | 0.5075 | 77.8976 |
| best_norefit | series | 2 | 1.4142 | 2.3594 | 60.6642 | -0.1404 | 1200 | 0.4875 | 69.5239 |
| best_norefit | series | 3 | 1.5367 | 2.4543 | 72.6486 | 0.0427 | 1200 | 0.5008 | 76.833 |
| best_norefit | store | 0 | 17.2858 | 22.3574 | 17.835 | -6.053 | 300 | 0.0 | 16.9802 |
| best_norefit | store | 1 | 18.1175 | 22.7547 | 19.632 | 1.4618 | 300 | 0.0 | 18.1036 |
| best_norefit | store | 2 | 18.0309 | 23.8805 | 18.7669 | -2.2793 | 300 | 0.0 | 17.4893 |
| best_norefit | store | 3 | 19.7424 | 25.0137 | 20.5563 | 4.5889 | 300 | 0.0 | 18.9679 |
| best_norefit | store_category | 0 | 8.5088 | 11.9751 | 28.9669 | -2.1602 | 900 | 0.0 | 25.0752 |
| best_norefit | store_category | 1 | 9.0126 | 11.9492 | 31.9828 | 0.3613 | 900 | 0.0 | 27.017 |
| best_norefit | store_category | 2 | 8.8544 | 11.7337 | 30.6683 | -0.8698 | 900 | 0.0 | 25.7652 |
| best_norefit | store_category | 3 | 10.6176 | 13.6212 | 37.7937 | 1.4229 | 900 | 0.0 | 30.6031 |
| best_norefit | total | 0 | 84.408 | 104.5701 | 8.3529 | -54.1648 | 30 | 0.0 | 8.2916 |
| best_norefit | total | 1 | 80.1898 | 122.1756 | 8.0659 | 23.6518 | 30 | 0.0 | 8.0128 |
| best_norefit | total | 2 | 72.5186 | 87.3054 | 6.9453 | -12.3144 | 30 | 0.0 | 7.034 |
| best_norefit | total | 3 | 98.5284 | 118.4247 | 9.7772 | 56.7279 | 30 | 0.0 | 9.4663 |
| best_refit | category | 0 | 39.0355 | 48.2488 | 11.552 | -16.6643 | 90 | 0.0 | 11.5036 |
| best_refit | category | 1 | 48.2252 | 58.6593 | 14.9418 | 14.0566 | 90 | 0.0 | 14.4565 |
| best_refit | category | 2 | 36.8424 | 45.8784 | 10.9312 | 0.0332 | 90 | 0.0 | 10.7207 |
| best_refit | category | 3 | 56.7271 | 75.1922 | 17.947 | 22.1084 | 90 | 0.0 | 16.3505 |
| best_refit | series | 0 | 1.3336 | 2.1243 | 63.5828 | -0.2114 | 1200 | 0.5067 | 75.9537 |
| best_refit | series | 1 | 1.3743 | 2.2172 | 62.7432 | -0.1107 | 1200 | 0.5075 | 75.5108 |
| best_refit | series | 2 | 1.3906 | 2.2994 | 58.4721 | -0.1285 | 1200 | 0.4875 | 68.3617 |
| best_refit | series | 3 | 1.5121 | 2.3697 | 71.291 | 0.09 | 1200 | 0.5008 | 75.6057 |
| best_refit | store | 0 | 17.2858 | 22.3574 | 17.835 | -6.053 | 300 | 0.0 | 16.9802 |
| best_refit | store | 1 | 17.4238 | 22.0224 | 18.9851 | 2.8826 | 300 | 0.0 | 17.4104 |
| best_refit | store | 2 | 16.2459 | 21.9242 | 16.779 | -1.7128 | 300 | 0.0 | 15.758 |
| best_refit | store | 3 | 17.4155 | 22.3513 | 18.0818 | 5.7494 | 300 | 0.0 | 16.7322 |
| best_refit | store_category | 0 | 8.5088 | 11.9751 | 28.9669 | -2.1602 | 900 | 0.0 | 25.0752 |
| best_refit | store_category | 1 | 8.8861 | 11.8049 | 31.7796 | 0.9009 | 900 | 0.0 | 26.6379 |
| best_refit | store_category | 2 | 8.3922 | 11.2276 | 29.0581 | -0.5842 | 900 | 0.0 | 24.4204 |
| best_refit | store_category | 3 | 10.111 | 13.0678 | 36.4117 | 1.9044 | 900 | 0.0 | 29.143 |
| best_refit | total | 0 | 84.408 | 104.5701 | 8.3529 | -54.1648 | 30 | 0.0 | 8.2916 |
| best_refit | total | 1 | 84.5933 | 124.5803 | 8.59 | 35.8855 | 30 | 0.0 | 8.4528 |
| best_refit | total | 2 | 72.2374 | 87.0866 | 6.9213 | -11.0679 | 30 | 0.0 | 7.0068 |
| best_refit | total | 3 | 98.0641 | 117.8275 | 9.709 | 54.1045 | 30 | 0.0 | 9.4217 |

### Results by lead-time bucket

| variant | level | bucket | MAE | RMSE | MAPE_nonzero | Bias | n | zero_share | WMAPE_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| best_norefit | category | 1-7 | 36.6857 | 43.5425 | 11.8369 | -0.0108 | 84 | 0.0 | 11.2549 |
| best_norefit | category | 15-30 | 49.1157 | 64.8398 | 14.9378 | 13.1792 | 192 | 0.0 | 14.08 |
| best_norefit | category | 8-14 | 45.9935 | 56.4016 | 13.7792 | -11.4391 | 84 | 0.0 | 13.6224 |
| best_norefit | series | 1-7 | 1.4564 | 2.4144 | 66.9118 | -0.1215 | 1120 | 0.5223 | 75.9735 |
| best_norefit | series | 15-30 | 1.4275 | 2.3198 | 65.4208 | -0.0957 | 2560 | 0.4945 | 74.3692 |
| best_norefit | series | 8-14 | 1.3902 | 2.2064 | 63.4017 | -0.1251 | 1120 | 0.4929 | 75.1832 |
| best_norefit | store | 1-7 | 15.5831 | 19.6406 | 17.0828 | -1.6842 | 280 | 0.0 | 15.936 |
| best_norefit | store | 15-30 | 19.0573 | 24.4798 | 19.9197 | 1.9544 | 640 | 0.0 | 18.2105 |
| best_norefit | store | 8-14 | 19.2609 | 24.8237 | 19.6616 | -5.2276 | 280 | 0.0 | 19.0157 |
| best_norefit | store_category | 1-7 | 8.4236 | 11.1089 | 30.8869 | -0.6781 | 840 | 0.0 | 25.843 |
| best_norefit | store_category | 15-30 | 9.6726 | 12.8715 | 33.6346 | 0.5292 | 1920 | 0.0 | 27.7285 |
| best_norefit | store_category | 8-14 | 9.1033 | 12.2816 | 30.8894 | -1.8663 | 840 | 0.0 | 26.9623 |
| best_norefit | total | 1-7 | 58.7683 | 73.8729 | 6.0705 | -8.3165 | 28 | 0.0 | 6.0099 |
| best_norefit | total | 15-30 | 89.5074 | 108.0338 | 8.7348 | 29.1196 | 64 | 0.0 | 8.553 |
| best_norefit | total | 8-14 | 96.2627 | 136.9943 | 9.4726 | -43.3492 | 28 | 0.0 | 9.5037 |
| best_refit | category | 1-7 | 35.5545 | 42.9174 | 11.453 | 0.0043 | 84 | 0.0 | 10.9079 |
| best_refit | category | 15-30 | 49.1878 | 64.4792 | 14.9497 | 13.8883 | 192 | 0.0 | 14.1006 |
| best_refit | category | 8-14 | 45.7629 | 56.115 | 13.7034 | -10.8198 | 84 | 0.0 | 13.5541 |
| best_refit | series | 1-7 | 1.4118 | 2.3202 | 64.034 | -0.104 | 1120 | 0.5223 | 73.6494 |
| best_refit | series | 15-30 | 1.4173 | 2.2733 | 64.8076 | -0.0802 | 2560 | 0.4945 | 73.8341 |
| best_refit | series | 8-14 | 1.3601 | 2.1419 | 62.0893 | -0.0991 | 1120 | 0.4929 | 73.5532 |
| best_refit | store | 1-7 | 14.31 | 17.9461 | 15.6668 | -1.0069 | 280 | 0.0 | 14.6341 |
| best_refit | store | 15-30 | 18.0246 | 23.3491 | 18.8463 | 2.789 | 640 | 0.0 | 17.2237 |
| best_refit | store | 8-14 | 17.7455 | 23.1789 | 18.0568 | -4.4401 | 280 | 0.0 | 17.5196 |
| best_refit | store_category | 1-7 | 8.0482 | 10.6936 | 29.6691 | -0.3944 | 840 | 0.0 | 24.6912 |
| best_refit | store_category | 15-30 | 9.4859 | 12.6535 | 33.1679 | 0.8759 | 1920 | 0.0 | 27.1933 |
| best_refit | store_category | 8-14 | 8.732 | 11.8601 | 29.7503 | -1.5422 | 840 | 0.0 | 25.8626 |
| best_refit | total | 1-7 | 61.6857 | 75.2311 | 6.3683 | -6.3498 | 28 | 0.0 | 6.3082 |
| best_refit | total | 15-30 | 90.2948 | 108.768 | 8.8313 | 32.0443 | 64 | 0.0 | 8.6283 |
| best_refit | total | 8-14 | 95.465 | 136.5459 | 9.4171 | -40.3686 | 28 | 0.0 | 9.425 |

### Reference model diagnostic segments

The following results describe the original calendar-only
rolling reference model, not the final tuned model.

| dimension | value | model | MAE | RMSE | MAPE_nonzero | Bias | n | zero_share | WMAPE_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| demand_class | erratic | prophet | 2.3648 | 3.1898 | 85.6786 | -0.0668 | 600 | 0.1733 | 78.2629 |
| demand_class | erratic | seasonal_naive | 2.6067 | 3.6611 | 95.8351 | 0.0267 | 600 | 0.1733 | 86.2659 |
| demand_class | erratic | trailing_mean_28 | 2.0996 | 2.8796 | 77.5576 | 0.0801 | 600 | 0.1733 | 69.4863 |
| demand_class | erratic | same_dow_mean_4w | 2.1779 | 2.9933 | 83.4488 | 0.0979 | 600 | 0.1733 | 72.0767 |
| demand_class | intermittent | prophet | 0.7337 | 1.1667 | 58.3817 | 0.0212 | 1800 | 0.6739 | 111.9142 |
| demand_class | intermittent | seasonal_naive | 0.7344 | 1.3936 | 79.9325 | -0.0944 | 1800 | 0.6739 | 112.0339 |
| demand_class | intermittent | trailing_mean_28 | 0.669 | 1.119 | 60.752 | -0.0776 | 1800 | 0.6739 | 102.046 |
| demand_class | intermittent | same_dow_mean_4w | 0.6878 | 1.1788 | 67.473 | -0.0817 | 1800 | 0.6739 | 104.9153 |
| demand_class | lumpy | prophet | 1.5731 | 2.362 | 74.3655 | 0.28 | 1680 | 0.6012 | 118.3536 |
| demand_class | lumpy | seasonal_naive | 1.4893 | 2.6464 | 98.8165 | -0.0536 | 1680 | 0.6012 | 112.0466 |
| demand_class | lumpy | trailing_mean_28 | 1.3637 | 2.1255 | 64.7935 | -0.0237 | 1680 | 0.6012 | 102.6006 |
| demand_class | lumpy | same_dow_mean_4w | 1.3424 | 2.2287 | 69.3385 | -0.0216 | 1680 | 0.6012 | 100.9964 |
| demand_class | smooth | prophet | 2.3201 | 3.1797 | 58.3051 | 0.3135 | 720 | 0.1056 | 42.7664 |
| demand_class | smooth | seasonal_naive | 2.8333 | 3.851 | 72.8417 | 0.1333 | 720 | 0.1056 | 52.2273 |
| demand_class | smooth | trailing_mean_28 | 2.2645 | 3.0749 | 56.1551 | -0.0426 | 720 | 0.1056 | 41.7416 |
| demand_class | smooth | same_dow_mean_4w | 2.3583 | 3.1857 | 61.4643 | -0.0194 | 720 | 0.1056 | 43.4716 |
| abc_class | A | prophet | 1.9008 | 2.7061 | 68.3581 | 0.1784 | 2280 | 0.3588 | 65.1989 |
| abc_class | A | seasonal_naive | 2.0158 | 3.1614 | 85.9815 | -0.043 | 2280 | 0.3588 | 69.144 |
| abc_class | A | trailing_mean_28 | 1.7012 | 2.5272 | 64.741 | -0.0023 | 2280 | 0.3588 | 58.3529 |
| abc_class | A | same_dow_mean_4w | 1.7339 | 2.624 | 70.9614 | 0.0098 | 2280 | 0.3588 | 59.4742 |
| abc_class | B | prophet | 1.2861 | 1.9617 | 59.7412 | 0.0557 | 1440 | 0.5174 | 99.0386 |
| abc_class | B | seasonal_naive | 1.4028 | 2.3055 | 83.5965 | 0.0014 | 1440 | 0.5174 | 108.0214 |
| abc_class | B | trailing_mean_28 | 1.2337 | 1.882 | 58.7593 | -0.1133 | 1440 | 0.5174 | 95.0038 |
| abc_class | B | same_dow_mean_4w | 1.259 | 1.9687 | 63.8809 | -0.1174 | 1440 | 0.5174 | 96.9519 |
| abc_class | C | prophet | 0.8028 | 1.6583 | 94.5019 | 0.1921 | 1080 | 0.7778 | 140.9744 |
| abc_class | C | seasonal_naive | 0.7519 | 1.8105 | 99.0301 | -0.0481 | 1080 | 0.7778 | 132.0325 |
| abc_class | C | trailing_mean_28 | 0.6761 | 1.3486 | 75.9019 | 0.006 | 1080 | 0.7778 | 118.7224 |
| abc_class | C | same_dow_mean_4w | 0.6775 | 1.4431 | 78.7258 | 0.0076 | 1080 | 0.7778 | 118.9837 |
| Promotion | 0 | prophet | 1.4693 | 2.2916 | 68.4773 | 0.1446 | 4800 | 0.5006 | 77.2315 |
| Promotion | 0 | seasonal_naive | 1.5475 | 2.6607 | 86.5965 | -0.0308 | 4800 | 0.5006 | 81.3403 |
| Promotion | 0 | trailing_mean_28 | 1.3303 | 2.1226 | 64.1241 | -0.0338 | 4800 | 0.5006 | 69.9237 |
| Promotion | 0 | same_dow_mean_4w | 1.3538 | 2.214 | 69.6859 | -0.0289 | 4800 | 0.5006 | 71.1564 |
| Festival_Window | 0 | prophet | 1.3621 | 2.1026 | 64.8083 | 0.1201 | 3640 | 0.5027 | 75.3363 |
| Festival_Window | 0 | seasonal_naive | 1.4703 | 2.5271 | 88.0395 | 0.0489 | 3640 | 0.5027 | 81.325 |
| Festival_Window | 0 | trailing_mean_28 | 1.274 | 2.0244 | 65.4108 | 0.0468 | 3640 | 0.5027 | 70.4658 |
| Festival_Window | 0 | same_dow_mean_4w | 1.3001 | 2.1301 | 70.7411 | 0.0532 | 3640 | 0.5027 | 71.9078 |
| Festival_Window | 1 | prophet | 1.8059 | 2.8032 | 79.7904 | 0.2216 | 1160 | 0.494 | 82.1207 |
| Festival_Window | 1 | seasonal_naive | 1.7897 | 3.0422 | 82.147 | -0.281 | 1160 | 0.494 | 81.3799 |
| Festival_Window | 1 | trailing_mean_28 | 1.507 | 2.4049 | 60.1567 | -0.2866 | 1160 | 0.494 | 68.5249 |
| Festival_Window | 1 | same_dow_mean_4w | 1.5222 | 2.4588 | 66.4321 | -0.2864 | 1160 | 0.494 | 69.218 |

## 8. Refit versus no-refit

The best_refit variant trains through each validation
origin and forecasts the following 30 days.

The best_norefit variant trains once through the
original training cutoff and forecasts 120 days.

Both variants are evaluated on the same 10,080 rows.

The first-block point forecasts agree, and the final
refit forecasts reproduce the confirmation results.

Refitting improves four of the five evaluation levels.
The total-demand level performs slightly better without
refitting.

The no-refit result is retained for a fairer comparison
with models trained once at the original cutoff.

## 9. Prediction intervals

Nominal interval coverage: 90 percent.
Uncertainty samples: 1,000.

| level | best_norefit | best_refit |
| --- | --- | --- |
| category | 82.2222 | 83.3333 |
| series | 88.0 | 88.4375 |
| store | 81.8333 | 85.6667 |
| store_category | 83.1667 | 84.2222 |
| total | 85.8333 | 87.5 |

Empirical coverage remains below the nominal target.

Intervals must be calibrated before production use.
Calibration is scheduled for Day 14.

## 10. Top-down product-level forecasting

Store-category forecasts are allocated using historical
product sales shares calculated through each origin.

The 28-day and 56-day windows were compared on the
same 128,160 fixed-cohort validation rows.

| variant | MAE | RMSE | WMAPE | MAPE_nonzero | Bias | n | zero_share | WMAPE_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| trailing_mean_28 | 0.8387 | 1.7009 | 0.8759 | 60.4307 | -0.0188 | 128160 | 0.6479 | 87.595 |
| top_down_28 | 0.841 | 1.6983 | 0.8783 | 61.1889 | 0.0004 | 128160 | 0.6479 | 87.8296 |
| top_down_56 | 0.8523 | 1.6992 | 0.8901 | 60.658 | 0.0004 | 128160 | 0.6479 | 89.0077 |
| same_dow_mean_4w | 0.8699 | 1.7858 | 0.9085 | 67.2488 | -0.0176 | 128160 | 0.6479 | 90.8499 |
| seasonal_naive | 1.0035 | 2.1986 | 1.048 | 88.4459 | 0.0101 | 128160 | 0.6479 | 104.798 |

### Demand-class results

| value | same_dow_mean_4w | seasonal_naive | top_down_28 | top_down_56 | trailing_mean_28 |
| --- | --- | --- | --- | --- | --- |
| erratic | 60.7514 | 73.7591 | 59.727 | 59.6277 | 59.217 |
| intermittent | 110.643 | 125.2883 | 107.5572 | 109.3372 | 106.9342 |
| lumpy | 97.7063 | 114.1588 | 93.4205 | 94.0093 | 93.3588 |
| smooth | 54.0379 | 63.3534 | 51.701 | 53.1429 | 52.3071 |

### ABC-class results

| value | same_dow_mean_4w | seasonal_naive | top_down_28 | top_down_56 | trailing_mean_28 |
| --- | --- | --- | --- | --- | --- |
| A | 75.7023 | 89.5556 | 72.3459 | 73.6879 | 72.4031 |
| B | 108.0471 | 121.6605 | 105.2486 | 106.3955 | 104.7146 |
| C | 125.261 | 140.0808 | 123.2414 | 123.8173 | 122.2966 |

The preferred top-down variant uses a 28-day window.

It narrowly underperforms the best statistical baseline
on overall WMAPE, but achieves slightly better RMSE.

It performs better than the trailing mean for smooth
demand and ABC class A on validation.

Top-down forecasting is retained as a candidate fallback,
not a replacement for direct product-level models.

No product-level prediction intervals are supplied.

## 11. Model serialization

- Aggregate models saved: 44.
- Training cutoff: 2015-08-19.
- Model format: Prophet JSON with wrapper metadata.
- Save/load verification: passed for all models.
- Reference forecast reproduction: passed.
- Storage: models/prophet/best_refit/.
- Models remain local and are excluded from Git.

These are validation-stage models, not production models.

## 12. Strengths and weaknesses

### Strengths

- Interpretable trend and seasonal components.
- Strong total-demand performance against baselines.
- Improved store forecasts with rolling refits.
- Explicit uncertainty intervals.
- Reproducible model serialization.
- Reconciled product allocation within each parent group.

### Weaknesses

- Weak direct forecasts for sparse individual demand.
- Intermittent and lumpy demand remain challenging.
- Individual forecasts underperform the trailing mean.
- Prediction intervals are not calibrated.
- Only four validation blocks informed tuning.
- Independently fitted aggregate levels are not
  guaranteed to reconcile with one another.

## 13. Assumptions and limitations

- Calendar information is assumed known in advance.
- Realized future promotion, price and assortment
  regressors are conditional experiments only.
- Festival uplift is injected into the dataset.
- Promotion is derived from dataset information.
- Fitted components do not establish causal effects.
- Fixed-cohort evaluation excludes 510 non-cohort
  candidate evaluation rows.
- Equal allocation is the zero-sales-group fallback.
- Holiday calendar completeness for future deployment
  requires additional verification.
- The holiday alias normalization must be reproducible.
- Independent test evaluation remains pending.
- Production model selection remains pending.

## 14. Reproduction commands

Run from the repository root using the project
Python environment.

```powershell
python -m src.datasets.prophet_cohort
python -m src.datasets.prophet_finalize
python -m src.models.prophet_batch
python -m src.models.prophet_intervals
python -m src.models.prophet_backtest
python -m src.models.prophet_diagnostics
python -m src.models.prophet_tuning
python -m src.models.prophet_grid
python -m src.models.prophet_confirmation
python -m src.models.prophet_final_comparison
python -m src.models.prophet_top_down
python -m pytest -q
```

These commands require the prepared Week 1 datasets,
evaluation indexes and baseline forecast artifacts.

Some earlier preparation and serialization operations
were executed as terminal scripts. Full raw-to-model
reproduction has not yet been independently verified.

Repeated experiment execution appends tracking records.

The executed notebook is available at
notebooks/03_prophet.ipynb.

## 15. Experiment provenance

Frozen configuration evidence:

| exp_id | model | variant | horizon_or_bucket | split | WMAPE | MAE | RMSE | Bias | n_rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11dd42c5d4a74299a2c25f541a391f25 | prophet | best_norefit | category:1-30 | val | 0.1334 | 45.4869 | 58.5397 | 4.3573 | 360 |
| 7df262984bd64ee8a5a33e75bc5f4c16 | prophet | best_norefit | series:1-30 | val | 0.7493 | 1.4256 | 2.3165 | -0.1086 | 4800 |
| 6ffe087680e74179b8b73c92dc43b308 | prophet | best_norefit | store:1-30 | val | 0.1789 | 18.2941 | 23.5244 | -0.5704 | 1200 |
| 2a732d9568054bf9b884b7786f714b9d | prophet | best_norefit | store_category:1-30 | val | 0.2713 | 9.2483 | 12.3431 | -0.3114 | 3600 |
| 4a4c2703df6342ca9e1ac693b7bee8cc | prophet | best_norefit | total:1-30 | val | 0.0821 | 83.9112 | 108.9822 | 3.4751 | 120 |
| 2995c5b4c06844a98381200f2fa788d8 | prophet | best_refit | category:1-30 | val | 0.1326 | 45.2076 | 58.154 | 4.8835 | 360 |
| 122c5fd7fce74b54be7b770cad249f62 | prophet | best_refit | series:1-30 | val | 0.7373 | 1.4027 | 2.2545 | -0.0902 | 4800 |
| 78809bf0c8f84934b5ef0c865ca2d84d | prophet | best_refit | store:1-30 | val | 0.1671 | 17.0927 | 22.1647 | 0.2165 | 1200 |
| 2af87e8367c645c5a387664337ba29ea | prophet | best_refit | store_category:1-30 | val | 0.2633 | 8.9745 | 12.0373 | 0.0152 | 3600 |
| 74724ed73d7246b78d1b2d65b4d0376d | prophet | best_refit | total:1-30 | val | 0.0829 | 84.8257 | 109.4561 | 6.1893 | 120 |

The complete experiment log is reports/experiments.csv.

## 16. Conclusion

Prophet is established as a documented validation
baseline. LSTM and CatBoost must be evaluated on
matched populations before production model selection.

The held-out test set remains locked for new scoring.
