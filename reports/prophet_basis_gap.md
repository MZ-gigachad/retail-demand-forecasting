# Prophet Aggregate Population Alignment

Validation-only evaluation.

## Population rules

- Fixed cohort: 1,068 mature store-product series.
- Full-cohort forecasts require full-cohort actuals.
- Cross-model aggregate comparisons use complete group-dates only.
- Missing series are not treated as zero-demand series.
- Rolling and legacy protocols are reported separately.
- CatBoost coverage remains unverified.
- No held-out test targets loaded.

## Basis-gap results

| Protocol | Level | Group-dates | Complete | Basis gap (%) |
|---|---|---:|---:|---:|
| rolling | category | 360 | 360 | 0.000000 |
| rolling | store | 1200 | 1200 | 0.000000 |
| rolling | store_category | 3600 | 3600 | 0.000000 |
| rolling | total | 120 | 120 | 0.000000 |
| legacy | category | 360 | 204 | 43.024194 |
| legacy | store | 1200 | 680 | 43.024194 |
| legacy | store_category | 3600 | 2040 | 43.024194 |
| legacy | total | 120 | 68 | 43.024194 |

## Exact-population baseline benchmarks

| Protocol | Level | Model | WMAPE (%) | Rows |
|---|---|---|---:|---:|
| rolling | category | seasonal_naive | 17.4246 | 360 |
| rolling | store | seasonal_naive | 22.4802 | 1200 |
| rolling | store_category | seasonal_naive | 33.1633 | 3600 |
| rolling | total | seasonal_naive | 13.2850 | 120 |
| rolling | category | trailing_mean_28 | 15.7687 | 360 |
| rolling | store | trailing_mean_28 | 18.5569 | 1200 |
| rolling | store_category | trailing_mean_28 | 26.5356 | 3600 |
| rolling | total | trailing_mean_28 | 12.9480 | 120 |
| rolling | category | same_dow_mean_4w | 13.2734 | 360 |
| rolling | store | same_dow_mean_4w | 17.0349 | 1200 |
| rolling | store_category | same_dow_mean_4w | 26.1046 | 3600 |
| rolling | total | same_dow_mean_4w | 9.6941 | 120 |
| legacy | category | seasonal_naive | 20.1562 | 204 |
| legacy | store | seasonal_naive | 24.1093 | 680 |
| legacy | store_category | seasonal_naive | 34.3726 | 2040 |
| legacy | total | seasonal_naive | 16.7637 | 68 |
| legacy | category | trailing_mean_28 | 16.7721 | 204 |
| legacy | store | trailing_mean_28 | 19.1103 | 680 |
| legacy | store_category | trailing_mean_28 | 26.5151 | 2040 |
| legacy | total | trailing_mean_28 | 14.2672 | 68 |
| legacy | category | same_dow_mean_4w | 14.7642 | 204 |
| legacy | store | same_dow_mean_4w | 18.0659 | 680 |
| legacy | store_category | same_dow_mean_4w | 26.5064 | 2040 |
| legacy | total | same_dow_mean_4w | 11.9059 | 68 |
