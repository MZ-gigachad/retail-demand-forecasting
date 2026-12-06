# Rolling-Origin Baseline Evaluation

Validation only. WMAPE is stored as a fraction in CSV files.

## Evaluation protocols

- Rolling-origin candidate: 128,670 rows.
- Legacy fixed-horizon: 73,090 rows.
- Primary target: raw recorded sales.
- Secondary target: cleaned sales.
- The two protocols have different eligibility and information cutoffs.
- Cross-protocol error differences are not direct model improvements.
- Candidate coverage is not yet verified for every model.
- Hierarchy results represent matched evaluation rows.
- Thirty-day totals exclude incomplete series-blocks.
- Promotion and festival segments are retrospective diagnostics.
- No new held-out test scoring was performed.

## Generation runtime

- Rolling: 0.6158 seconds for all three models.
- Legacy: 0.4201 seconds for all three models.

## legacy_fixed_horizon_bucketed

| Model | Arena | WMAPE (%) | MAE | RMSE | Bias | Rows |
|---|---|---:|---:|---:|---:|---:|
| seasonal_naive | daily_series | 106.0410 | 1.0193 | 2.2493 | 0.0024 | 73,090 |
| seasonal_naive | daily_series_clean_target | 106.1121 | 1.0119 | 2.1927 | 0.0100 | 73,090 |
| seasonal_naive | complete_30d_totals | 34.0084 | 9.6914 | 17.8806 | 0.1361 | 2,145 |
| seasonal_naive | matched_total | 16.6811 | 172.3382 | 201.0649 | 2.5441 | 68 |
| seasonal_naive | matched_category | 20.0689 | 69.1127 | 85.1033 | 0.8480 | 204 |
| seasonal_naive | matched_store | 23.9776 | 24.7721 | 31.7001 | 0.2544 | 680 |
| seasonal_naive | matched_store_category | 34.2918 | 11.8093 | 15.7613 | 0.0848 | 2,040 |
| trailing_mean_28 | daily_series | 88.9181 | 0.8547 | 1.7330 | -0.0330 | 73,090 |
| trailing_mean_28 | daily_series_clean_target | 88.8299 | 0.8471 | 1.6609 | -0.0254 | 73,090 |
| trailing_mean_28 | complete_30d_totals | 33.1605 | 9.4498 | 18.7502 | -0.7620 | 2,145 |
| trailing_mean_28 | matched_total | 14.2968 | 147.7048 | 183.1096 | -35.4265 | 68 |
| trailing_mean_28 | matched_category | 16.7507 | 57.6856 | 72.4187 | -11.8088 | 204 |
| trailing_mean_28 | matched_store | 19.0816 | 19.7139 | 26.2245 | -3.5426 | 680 |
| trailing_mean_28 | matched_store_category | 26.4659 | 9.1143 | 12.3837 | -1.1809 | 2,040 |
| same_dow_mean_4w | daily_series | 92.0907 | 0.8852 | 1.8229 | -0.0296 | 73,090 |
| same_dow_mean_4w | daily_series_clean_target | 92.0328 | 0.8776 | 1.7562 | -0.0220 | 73,090 |
| same_dow_mean_4w | complete_30d_totals | 32.7504 | 9.3329 | 18.4466 | -0.7902 | 2,145 |
| same_dow_mean_4w | matched_total | 11.8643 | 122.5735 | 153.8998 | -31.7647 | 68 |
| same_dow_mean_4w | matched_category | 14.7417 | 50.7672 | 63.8550 | -10.5882 | 204 |
| same_dow_mean_4w | matched_store | 17.9622 | 18.5574 | 24.6086 | -3.1765 | 680 |
| same_dow_mean_4w | matched_store_category | 26.4480 | 9.1081 | 12.4200 | -1.0588 | 2,040 |

## rolling_origin_candidate

| Model | Arena | WMAPE (%) | MAE | RMSE | Bias | Rows |
|---|---|---:|---:|---:|---:|---:|
| seasonal_naive | daily_series | 104.8324 | 1.0028 | 2.1959 | 0.0099 | 128,670 |
| seasonal_naive | daily_series_clean_target | 104.8907 | 0.9958 | 2.1465 | 0.0171 | 128,670 |
| seasonal_naive | complete_30d_totals | 40.4135 | 11.5978 | 20.5031 | 0.2963 | 4,289 |
| seasonal_naive | matched_total | 13.2258 | 135.6583 | 167.5145 | 10.5917 | 120 |
| seasonal_naive | matched_category | 17.3595 | 59.3528 | 74.9848 | 3.5306 | 360 |
| seasonal_naive | matched_store | 22.4260 | 23.0025 | 29.8122 | 1.0592 | 1,200 |
| seasonal_naive | matched_store_category | 33.1129 | 11.3214 | 15.0988 | 0.3531 | 3,600 |
| trailing_mean_28 | daily_series | 87.6280 | 0.8382 | 1.6986 | -0.0189 | 128,670 |
| trailing_mean_28 | daily_series_clean_target | 87.5333 | 0.8310 | 1.6320 | -0.0117 | 128,670 |
| trailing_mean_28 | complete_30d_totals | 30.7351 | 8.8203 | 17.3937 | -0.5684 | 4,289 |
| trailing_mean_28 | matched_total | 12.9569 | 132.9000 | 165.8456 | -20.3155 | 120 |
| trailing_mean_28 | matched_category | 15.7473 | 53.8405 | 67.6626 | -6.7718 | 360 |
| trailing_mean_28 | matched_store | 18.5606 | 19.0377 | 25.1583 | -2.0315 | 1,200 |
| trailing_mean_28 | matched_store_category | 26.5055 | 9.0623 | 12.2358 | -0.6772 | 3,600 |
| same_dow_mean_4w | daily_series | 90.8768 | 0.8693 | 1.7834 | -0.0178 | 128,670 |
| same_dow_mean_4w | daily_series_clean_target | 90.8127 | 0.8621 | 1.7234 | -0.0105 | 128,670 |
| same_dow_mean_4w | complete_30d_totals | 30.8293 | 8.8473 | 17.4560 | -0.5336 | 4,289 |
| same_dow_mean_4w | matched_total | 9.6768 | 99.2562 | 125.7988 | -19.0729 | 120 |
| same_dow_mean_4w | matched_category | 13.2581 | 45.3299 | 57.2266 | -6.3576 | 360 |
| same_dow_mean_4w | matched_store | 17.0039 | 17.4410 | 23.1206 | -1.9073 | 1,200 |
| same_dow_mean_4w | matched_store_category | 26.0570 | 8.9090 | 12.1096 | -0.6358 | 3,600 |
