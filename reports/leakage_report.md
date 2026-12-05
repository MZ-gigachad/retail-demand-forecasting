# Day 7 Leakage and Consistency Report

- Passed checks: 19
- Failed checks: 0
- Failed stage processes: 0

| Check | Status | Details | Seconds |
|---|---|---|---:|
| Chronological split separation | PASS | Chronological boundaries and unique keys verified | 0.08 |
| CatBoost split and origin separation | PASS | 9 CatBoost datasets verified | 2.15 |
| LSTM target-window separation | PASS | 495,053 windows verified | 0.14 |
| Prophet split separation | PASS | 151,676 Prophet rows verified | 0.07 |
| Target integrity | PASS | Valid raw targets; no repaired evaluation rows | 1.17 |
| Common evaluation index | PASS | 276,130 shared keys verified | 2.77 |
| Forbidden feature and fit-cutoff audit | PASS | 576 feature-list entries checked | 0.0 |
| Baseline prediction integrity | PASS | All baseline predictions finite and nonnegative | 1.42 |
| Future poisoning and fit isolation | PASS | H7/H14/H30 fitted objects and training features unchanged after future poisoning | 13.02 |
| Feature perturbation and horizon shifts | PASS | H1/H7/H14/H30 protected periods verified; positive response after allowed date | 8.75 |
| Batch versus serving parity | PASS | 9 serving parity comparisons passed using persisted development pipelines | 8.92 |
| Deliberate leakage negative control | PASS | Deliberately leaky future feature detected | 0.12 |
| Independent scaler provenance | PASS | 1,076 series scalers independently verified from 1,273,575 training rows | 0.56 |
| Training-only climatology provenance | PASS | 3,294 climatology rows recomputed from training-only observations | 0.51 |
| Numeric horizon-shift audit | PASS | 15 numerical lag checks; all history features marked horizon-shifted | 2.71 |
| Sampled artifact reproducibility | PASS | Three sampled feature exports reproduced byte-for-byte; 24 pipeline files checked | 5.63 |
| Evaluation row ledger reconciliation | PASS | 1,669,875 input rows reconciled; 357,092 initial evaluation rows; 276,130 shared evaluation rows | 16.56 |
| Prophet shared evaluation scope | PASS | All 40 Prophet series covered; 10,240 comparable evaluation keys | 0.22 |
| All CatBoost targets and duplicate keys | PASS | 12 CatBoost datasets checked for duplicate keys and invalid targets | 0.46 |

## Issues found and fixed

The initial random audit sample failed price-quartile validation. A deterministic price-diverse sample was substituted without weakening production validation.

Unverified planned features are excluded from deployment parity. Training-only comparisons also verify all feature columns.

## Scope and limitations

- Perturbation and serving checks are sampled.
- Scaler provenance is independently recomputed.
- Climatology uses the existing fitter on training-only data.
- Reproducibility covers sampled transformations and pipeline serialization, not two complete raw-data rebuilds.
- Prophet aggregate forecasts require separate evaluation.
- Test drift is informational and must not drive tuning.

## Informational diagnostics

```json
{
  "ledger": {
    "clean_rows": 1669875,
    "initial_eligible_rows": 357092,
    "initial_excluded_rows": 1312783,
    "shared_rows": 276130,
    "additional_coverage_exclusions": 80962
  },
  "prophet_scope": {
    "selected_series": 40,
    "shared_rows": 10240,
    "split_counts": {
      "test": 7520,
      "val": 2720
    }
  },
  "cold_start": {
    "total_series": 1080,
    "training_series": 1076,
    "unseen_series": 4,
    "weak_training_series": 7,
    "scaler_sources": {
      "series": 1069,
      "category": 11
    }
  },
  "drift": [
    {
      "horizon": 7,
      "split": "val",
      "feature": "lag_1",
      "train_mean": 1.2575151920318604,
      "evaluation_mean": 0.9422807693481445,
      "standardized_mean_shift": -0.10348315035009012,
      "large_shift": false
    },
    {
      "horizon": 7,
      "split": "test",
      "feature": "lag_1",
      "train_mean": 1.2575151920318604,
      "evaluation_mean": 1.0201630592346191,
      "standardized_mean_shift": -0.07791644781387091,
      "large_shift": false
    },
    {
      "horizon": 7,
      "split": "val",
      "feature": "lag_7",
      "train_mean": 1.2598830461502075,
      "evaluation_mean": 0.9461825489997864,
      "standardized_mean_shift": -0.10279854292680483,
      "large_shift": false
    },
    {
      "horizon": 7,
      "split": "test",
      "feature": "lag_7",
      "train_mean": 1.2598830461502075,
      "evaluation_mean": 1.0149775743484497,
      "standardized_mean_shift": -0.08025465654251225,
      "large_shift": false
    },
    {
      "horizon": 7,
      "split": "val",
      "feature": "rolling_mean_28",
      "train_mean": 1.2632437944412231,
      "evaluation_mean": 0.9453226923942566,
      "standardized_mean_shift": -0.13007072423449953,
      "large_shift": false
    },
    {
      "horizon": 7,
      "split": "test",
      "feature": "rolling_mean_28",
      "train_mean": 1.2632437944412231,
      "evaluation_mean": 1.0126451253890991,
      "standardized_mean_shift": -0.10252716842619679,
      "large_shift": false
    },
    {
      "horizon": 7,
      "split": "val",
      "feature": "rolling_std_28",
      "train_mean": 1.1908295154571533,
      "evaluation_mean": 1.0203603506088257,
      "standardized_mean_shift": -0.11783016343879085,
      "large_shift": false
    },
    {
      "horizon": 7,
      "split": "test",
      "feature": "rolling_std_28",
      "train_mean": 1.1908295154571533,
      "evaluation_mean": 1.0986323356628418,
      "standardized_mean_shift": -0.0637277056729001,
      "large_shift": false
    },
    {
      "horizon": 7,
      "split": "val",
      "feature": "promo_share_28",
      "train_mean": 0.013368125073611736,
      "evaluation_mean": 0.014271487481892109,
      "standardized_mean_shift": 0.009069543922871298,
      "large_shift": false
    },
    {
      "horizon": 7,
      "split": "test",
      "feature": "promo_share_28",
      "train_mean": 0.013368125073611736,
      "evaluation_mean": 0.01411956176161766,
      "standardized_mean_shift": 0.0075442457917857765,
      "large_shift": false
    },
    {
      "horizon": 7,
      "split": "val",
      "feature": "temp_normal",
      "train_mean": 25.262792587280273,
      "evaluation_mean": 26.30545425415039,
      "standardized_mean_shift": 0.2490434307224027,
      "large_shift": false
    },
    {
      "horizon": 7,
      "split": "test",
      "feature": "temp_normal",
      "train_mean": 25.262792587280273,
      "evaluation_mean": 24.087692260742188,
      "standardized_mean_shift": -0.2806768734891217,
      "large_shift": false
    },
    {
      "horizon": 14,
      "split": "val",
      "feature": "lag_1",
      "train_mean": 1.2596499919891357,
      "evaluation_mean": 0.9469792246818542,
      "standardized_mean_shift": -0.10245990333846453,
      "large_shift": false
    },
    {
      "horizon": 14,
      "split": "test",
      "feature": "lag_1",
      "train_mean": 1.2596499919891357,
      "evaluation_mean": 1.0153017044067383,
      "standardized_mean_shift": -0.0800711308646497,
      "large_shift": false
    },
    {
      "horizon": 14,
      "split": "val",
      "feature": "lag_7",
      "train_mean": 1.2615858316421509,
      "evaluation_mean": 0.9524334669113159,
      "standardized_mean_shift": -0.10115762488628652,
      "large_shift": false
    },
    {
      "horizon": 14,
      "split": "test",
      "feature": "lag_7",
      "train_mean": 1.2615858316421509,
      "evaluation_mean": 1.011582374572754,
      "standardized_mean_shift": -0.08180353384170147,
      "large_shift": false
    },
    {
      "horizon": 14,
      "split": "val",
      "feature": "rolling_mean_28",
      "train_mean": 1.2654544115066528,
      "evaluation_mean": 0.9419469833374023,
      "standardized_mean_shift": -0.13209709048070256,
      "large_shift": false
    },
    {
      "horizon": 14,
      "split": "test",
      "feature": "rolling_mean_28",
      "train_mean": 1.2654544115066528,
      "evaluation_mean": 1.010830283164978,
      "standardized_mean_shift": -0.10397012121317735,
      "large_shift": false
    },
    {
      "horizon": 14,
      "split": "val",
      "feature": "rolling_std_28",
      "train_mean": 1.192099690437317,
      "evaluation_mean": 1.015034794807434,
      "standardized_mean_shift": -0.12221650633098038,
      "large_shift": false
    },
    {
      "horizon": 14,
      "split": "test",
      "feature": "rolling_std_28",
      "train_mean": 1.192099690437317,
      "evaluation_mean": 1.0980699062347412,
      "standardized_mean_shift": -0.0649027108135337,
      "large_shift": false
    },
    {
      "horizon": 14,
      "split": "val",
      "feature": "promo_share_28",
      "train_mean": 0.013420130126178265,
      "evaluation_mean": 0.012992186471819878,
      "standardized_mean_shift": -0.0042865879401443995,
      "large_shift": false
    },
    {
      "horizon": 14,
      "split": "test",
      "feature": "promo_share_28",
      "train_mean": 0.013420130126178265,
      "evaluation_mean": 0.014421605505049229,
      "standardized_mean_shift": 0.010031489514329058,
      "large_shift": false
    },
    {
      "horizon": 14,
      "split": "val",
      "feature": "temp_normal",
      "train_mean": 25.259925842285156,
      "evaluation_mean": 26.30545425415039,
      "standardized_mean_shift": 0.24948473268111274,
      "large_shift": false
    },
    {
      "horizon": 14,
      "split": "test",
      "feature": "temp_normal",
      "train_mean": 25.259925842285156,
      "evaluation_mean": 24.087692260742188,
      "standardized_mean_shift": -0.2797192103171343,
      "large_shift": false
    },
    {
      "horizon": 30,
      "split": "val",
      "feature": "lag_1",
      "train_mean": 1.2647250890731812,
      "evaluation_mean": 0.9399315714836121,
      "standardized_mean_shift": -0.10601369378393757,
      "large_shift": false
    },
    {
      "horizon": 30,
      "split": "test",
      "feature": "lag_1",
      "train_mean": 1.2647250890731812,
      "evaluation_mean": 1.010467290878296,
      "standardized_mean_shift": -0.08299059833476316,
      "large_shift": false
    },
    {
      "horizon": 30,
      "split": "val",
      "feature": "lag_7",
      "train_mean": 1.2673358917236328,
      "evaluation_mean": 0.9358970522880554,
      "standardized_mean_shift": -0.10800223081274955,
      "large_shift": false
    },
    {
      "horizon": 30,
      "split": "test",
      "feature": "lag_7",
      "train_mean": 1.2673358917236328,
      "evaluation_mean": 1.0100815296173096,
      "standardized_mean_shift": -0.08382857314220783,
      "large_shift": false
    },
    {
      "horizon": 30,
      "split": "val",
      "feature": "rolling_mean_28",
      "train_mean": 1.2705788612365723,
      "evaluation_mean": 0.9275044798851013,
      "standardized_mean_shift": -0.139453451626371,
      "large_shift": false
    },
    {
      "horizon": 30,
      "split": "test",
      "feature": "rolling_mean_28",
      "train_mean": 1.2705788612365723,
      "evaluation_mean": 1.0082728862762451,
      "standardized_mean_shift": -0.10662257393379461,
      "large_shift": false
    },
    {
      "horizon": 30,
      "split": "val",
      "feature": "rolling_std_28",
      "train_mean": 1.1951265335083008,
      "evaluation_mean": 1.000799298286438,
      "standardized_mean_shift": -0.13370321492693274,
      "large_shift": false
    },
    {
      "horizon": 30,
      "split": "test",
      "feature": "rolling_std_28",
      "train_mean": 1.1951265335083008,
      "evaluation_mean": 1.097785472869873,
      "standardized_mean_shift": -0.06697369381546711,
      "large_shift": false
    },
    {
      "horizon": 30,
      "split": "val",
      "feature": "promo_share_28",
      "train_mean": 0.013497318141162395,
      "evaluation_mean": 0.009596401825547218,
      "standardized_mean_shift": -0.038940170404296495,
      "large_shift": false
    },
    {
      "horizon": 30,
      "split": "test",
      "feature": "promo_share_28",
      "train_mean": 0.013497318141162395,
      "evaluation_mean": 0.015234588645398617,
      "standardized_mean_shift": 0.017341979165899683,
      "large_shift": false
    },
    {
      "horizon": 30,
      "split": "val",
      "feature": "temp_normal",
      "train_mean": 25.240995407104492,
      "evaluation_mean": 26.30545425415039,
      "standardized_mean_shift": 0.253338532507397,
      "large_shift": false
    },
    {
      "horizon": 30,
      "split": "test",
      "feature": "temp_normal",
      "train_mean": 25.240995407104492,
      "evaluation_mean": 24.087692260742188,
      "standardized_mean_shift": -0.27448325263718876,
      "large_shift": false
    }
  ]
}
```
