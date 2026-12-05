# Model-Ready Datasets

## Overview

Retail Demand Forecasting and Inventory Optimization Platform.

The datasets originate from the M5 Forecasting Accuracy benchmark with documented retail adaptations. Observed sales are used as a proxy for demand.

The current release contains development preprocessing artifacts and model-ready datasets, not trained forecasting models.

- Clean observations: 1,669,875
- Store-product series: 1,080
- First date: 2011-01-29
- Last date: 2016-05-22

## Chronological split

| Split | Start | End | Days | Rows | Series | Holiday dates |
|---|---|---|---:|---:|---:|---:|
| train | 2011-01-29 | 2015-05-21 | 1574 | 1,273,575 | 1,076 | 98 |
| val | 2015-05-22 | 2015-09-18 | 120 | 129,540 | 1,080 | 5 |
| test | 2015-09-19 | 2016-05-15 | 240 | 259,200 | 1,080 | 17 |
| excluded | 2016-05-16 | 2016-05-22 | 7 | 7,560 | 1,080 | 1 |

The chronological split prevents random mixing of past and future observations. The final seven days are excluded under the configured lookahead policy.

### Holidays represented in each split

- **train:** Bakrid, Buddha Purnima, Christmas, Diwali, Dr. B. R. Ambedkar's Jayanti, Dussehra, Eid, Ganesh Chaturthi, Good Friday, Guru Nanak's Jayanti, Holi, Id-ul-Fitr, Id-ul-Zuha (Bakrid), Independence Day, Janmashtami (Vaishnava), Maha Shivaratri, Mahatma Gandhi's Jayanti, Mahavir Jayanti, Milad-un-Nabi, Muharram, New Year, Onam, Pongal, Ram Navami, Republic Day
- **val:** Eid, Ganesh Chaturthi, Independence Day, Janmashtami (Vaishnava), Onam
- **test:** Bakrid, Christmas, Diwali, Dr. B. R. Ambedkar's Jayanti, Dussehra, Good Friday, Guru Nanak's Jayanti, Holi, Id-ul-Zuha (Bakrid), Mahatma Gandhi's Jayanti, Mahavir Jayanti, Milad-un-Nabi, Muharram, New Year, Pongal, Ram Navami, Republic Day
- **excluded:** Buddha Purnima

## Evaluation protocol

- Training target: cleaned Units_Sold.
- Evaluation target: valid Units_Sold_Raw.
- Minimum evaluation history: 90 days.
- Repaired and invalid evaluation targets are excluded.
- Direct horizons: 7, 14 and 30 days.
- Serving buckets: days 1-7, 8-14 and 15-30.
- Forecast information is restricted by the model horizon.
- Test observations are not used for model selection.
- Three expanding-window development CV folds are configured.

| Evaluation scope | Total | Validation | Test |
|---|---:|---:|---:|
| initial | 357,092 | 97,905 | 259,187 |
| shared_all_models | 276,130 | 73,090 | 203,040 |
| prophet_selected | 10,240 | 2,720 | 7,520 |

The original evaluation index is retained for provenance. Final cross-model scoring must use the shared all-model index. Prophet individual-series comparisons use the selected-series intersection.

Existing CatBoost and Prophet in_eval flags refer to the initial evaluation policy and must not replace the finalized scoring indices.

## CatBoost datasets

Separate training, validation, test and expanded validation datasets are stored for each direct horizon.

The feature lists distinguish full, lean and optional trend variants. Unverified planned features are excluded from the default deployable feature sets.

Training rows are filtered using horizon-specific historical warm-up requirements.

## Prophet datasets

Aggregate levels include total, category, store and store-category series.

Forty individual series are selected using training-only demand classification and ABC stratification.

Native holiday regressors are available. Realized future prices and promotions are not assumed to be known at forecast time.

Aggregate forecasts require separate evaluation.

## LSTM datasets

- Historical input length: 56 days.
- Forecast output length: 30 days.
- Historical input channels: 7.
- Future calendar covariates: 6.
- Static categorical codes: 4.
- Training sample stride: 7 days.
- Evaluation sample stride: 1 day.
- Default batch size: 64.
- Target scaling: per-series log1p standardization.
- Category/global fallback handles weak or unseen series.
- Entire target windows must remain inside their split.
- Memory-mapped arrays avoid loading every window into RAM.

Example loading code:

```python
from src.config import PROCESSED_DIR
from src.datasets.lstm_generator import LSTMBatchGenerator

generator = LSTMBatchGenerator(
    PROCESSED_DIR / 'lstm',
    split='train',
    batch_size=64,
    shuffle=True,
)
inputs, targets = generator[0]
```

## Dataset inventory

| Dataset | Files | Total size (MiB) |
|---|---:|---:|
| catboost | 20 | 144.41 |
| prophet | 7 | 0.53 |
| lstm | 12 | 51.30 |
| baselines | 5 | 2.27 |

### catboost files

| File | Rows | Size (MiB) |
|---|---:|---:|
| `data/processed/catboost/cat_features.json` | - | 0.000 |
| `data/processed/catboost/features_catboost_full.json` | - | 0.001 |
| `data/processed/catboost/features_catboost_full_no_trend.json` | - | 0.001 |
| `data/processed/catboost/features_catboost_full_with_trend.json` | - | 0.001 |
| `data/processed/catboost/features_catboost_lean.json` | - | 0.000 |
| `data/processed/catboost/features_catboost_lean_no_trend.json` | - | 0.000 |
| `data/processed/catboost/features_catboost_lean_with_trend.json` | - | 0.000 |
| `data/processed/catboost/h14/test.parquet` | 259,187 | 7.415 |
| `data/processed/catboost/h14/train.parquet` | 1,229,459 | 34.739 |
| `data/processed/catboost/h14/val.parquet` | 97,905 | 2.831 |
| `data/processed/catboost/h14/val_all.parquet` | 115,388 | 3.352 |
| `data/processed/catboost/h30/test.parquet` | 259,187 | 7.417 |
| `data/processed/catboost/h30/train.parquet` | 1,212,299 | 34.352 |
| `data/processed/catboost/h30/val.parquet` | 97,905 | 2.836 |
| `data/processed/catboost/h30/val_all.parquet` | 98,108 | 2.841 |
| `data/processed/catboost/h7/test.parquet` | 259,187 | 7.419 |
| `data/processed/catboost/h7/train.parquet` | 1,236,991 | 34.824 |
| `data/processed/catboost/h7/val.parquet` | 97,905 | 2.841 |
| `data/processed/catboost/h7/val_all.parquet` | 122,948 | 3.537 |
| `data/processed/catboost/manifest.json` | - | 0.004 |

### prophet files

| File | Rows | Size (MiB) |
|---|---:|---:|
| `data/processed/prophet/eval_index_selected.parquet` | 10,240 | 0.006 |
| `data/processed/prophet/holidays.parquet` | 135 | 0.004 |
| `data/processed/prophet/levels.parquet` | 85,404 | 0.331 |
| `data/processed/prophet/manifest.json` | - | 0.001 |
| `data/processed/prophet/selected_series_metadata.parquet` | 40 | 0.009 |
| `data/processed/prophet/series_selected.parquet` | 66,272 | 0.130 |
| `data/processed/prophet/training_series_classes.parquet` | 1,076 | 0.053 |

### lstm files

| File | Rows | Size (MiB) |
|---|---:|---:|
| `data/processed/lstm/covariate_names.json` | - | 0.000 |
| `data/processed/lstm/dates.npy` | - | 6.370 |
| `data/processed/lstm/eval_index_h14.parquet` | 308,521 | 0.016 |
| `data/processed/lstm/eval_index_h30.parquet` | 325,785 | 0.017 |
| `data/processed/lstm/eval_index_h7.parquet` | 300,963 | 0.016 |
| `data/processed/lstm/evaluation_coverage.json` | - | 0.000 |
| `data/processed/lstm/manifest.json` | - | 0.001 |
| `data/processed/lstm/samples_test.parquet` | 227,880 | 0.158 |
| `data/processed/lstm/samples_train.parquet` | 169,218 | 0.025 |
| `data/processed/lstm/samples_val.parquet` | 97,955 | 0.066 |
| `data/processed/lstm/series_index.parquet` | 1,080 | 0.035 |
| `data/processed/lstm/series_values.npy` | - | 44.591 |

### baselines files

| File | Rows | Size (MiB) |
|---|---:|---:|
| `data/processed/baselines/h14.parquet` | 276,130 | 0.725 |
| `data/processed/baselines/h30.parquet` | 276,130 | 0.738 |
| `data/processed/baselines/h7.parquet` | 276,130 | 0.728 |
| `data/processed/baselines/manifest.json` | - | 0.001 |
| `data/processed/baselines/metrics.csv` | - | 0.079 |

## Fitted preprocessing artifacts

| Horizon | Fit cutoff | Fit rows | Features | Fallback scalers |
|---|---|---:|---:|---:|
| h7 | 2015-05-21 | 1,273,575 | 79 | 7 |
| h14 | 2015-05-21 | 1,273,575 | 79 | 7 |
| h30 | 2015-05-21 | 1,273,575 | 79 | 7 |

Development preprocessing is fitted on training rows only. Train-validation and deployment refits are future lifecycle stages and are not represented as completed artifacts.

## Leakage controls

- Passed audit checks: 19.
- Failed audit checks: 0.
- Full-data and sampled verification are distinguished.
- See [leakage report](../reports/leakage_report.md).
- See [baseline metrics](../reports/baseline_metrics.md).

## Known limitations

- Inventory is simulated rather than observed warehouse stock.
- Festival uplift and retail adaptations are semi-synthetic.
- Promotions and prices include derived fields.
- Recorded sales do not necessarily equal unconstrained demand.
- Direct models use horizon-restricted historical information.
- Unverified future plans are excluded from default features.
- Cold-start series use fallback scaling.
- Full raw-data rebuild reproducibility is not yet verified.
- PostgreSQL, application APIs and dashboard are not part of the current dataset release.

## Machine-readable provenance

The generated models/manifest.json records artifact hashes, schemas, counts, configuration and source Git revision.

A dirty-worktree flag indicates when generation occurred before the corresponding changes were committed.
