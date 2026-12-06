# Prophet Configuration Selection

Frozen date: 2026-12-06

Selection uses four validation blocks only.
Held-out test targets were not used.

## Selected configurations

- Aggregate: raw_grid_winner.
- Individual: regularized_grid_winner.
- Calendar-only inputs and normalized holidays.
- Separate aggregate and individual arenas.
- Nominal 90% intervals with 1000 samples.

## Confirmation ranking

                variant  aggregate_WMAPE  aggregate_MAE  aggregate_abs_bias  series_WMAPE  series_MAE  series_abs_bias
           original_v8b         0.161640      39.101870            2.977962      0.772315    1.469330         0.144643
        raw_grid_winner         0.161496      39.025137            2.826142      0.771745    1.468246         0.141659
regularized_grid_winner         0.166126      40.224536            7.789462      0.737270    1.402656         0.090150

## Structural variant ranking

variant  conditional  selection_score       MAE  abs_bias
    V8b        False         0.161640 39.101870  2.977962
     V3        False         0.162761 40.613444  2.664015
     V5        False         0.165116 40.207520  0.796681
     V4        False         0.165638 41.187819  1.830916
    V8a        False         0.165936 41.429693  2.602517
     V7        False         0.167360 41.823176  1.664137
     V6        False         0.167602 41.823977  1.678631
     V1         True         0.170568 43.386120  4.295187
     V2         True         0.172589 44.012246  6.415714

## Final comparison

         level  best_norefit  best_refit  refit_WMAPE_pct  norefit_WMAPE_pct  refit_improvement_pct    best_baseline  baseline_WMAPE  baseline_WMAPE_pct  refit_skill_pct  norefit_skill_pct
      category      0.133439    0.132620        13.261993          13.343928               0.614027 same_dow_mean_4w        0.132734           13.273426         0.086132          -0.531156
        series      0.749310    0.737270        73.726980          74.930999               1.606837 trailing_mean_28        0.699237           69.923659        -5.439248          -7.161153
         store      0.178891    0.167143        16.714306          17.889110               6.567150 same_dow_mean_4w        0.170349           17.034926         1.882135          -5.014313
store_category      0.271307    0.263275        26.327511          27.130749               2.960620 same_dow_mean_4w        0.261046           26.104574        -0.854015          -3.931018
         total      0.082053    0.082948         8.294764           8.205339              -1.089839 same_dow_mean_4w        0.096941            9.694052        14.434505          15.356977

## Findings and limitations

- Original V8b did not win either final arena.
- Regularized winner improved individual forecasts
  but performed worse on the aggregate arena.
- Raw grid winner had only a marginal aggregate
  advantage over original V8b.
- Individual Prophet still loses to trailing mean.
- Store-category Prophet loses to same-weekday mean.
- Refit helps four levels but not total demand.
- Realized future regressors are not primary inputs.
- Interval calibration remains pending Day 14.
- Four validation blocks limit selection confidence.

## Experiment evidence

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
