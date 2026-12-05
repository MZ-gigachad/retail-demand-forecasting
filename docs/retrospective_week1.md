# Week 1 Retrospective

## Milestones

- M1: Dataset and environment established.
- M2: Data cleaning and EDA completed.
- M3: Feature pipeline and model-ready datasets prepared.

## Achievements

- 1,669,875 cleaned observations.
- 1,080 store-product series.
- 79 registered features.
- Forecast horizons: 7, 14 and 30 days.
- 12 CatBoost dataset files.
- 44 aggregate and 40 selected Prophet series.
- 495,053 LSTM sample windows.
- 276,130 shared evaluation observations.
- 10,240 selected Prophet evaluation observations.
- Three horizon-aware baselines.
- 19 passing leakage checks.
- 190 passing local tests.
- Isolated snapshot: 186 passed, 4 skipped.

## Challenges and Solutions

| Challenge | Solution |
|---|---|
| EDA export delays | Plotly and Kaleido troubleshooting |
| Temporal leakage | Horizon-shifted features |
| Datetime precision | Consistent date normalization |
| Evaluation alignment | Finalized comparison indices |
| Memory limitations | Memory-mapped arrays and streaming batches |
| Repository portability | Generated artifacts excluded from Git |

## Engineering Decisions

- Chronological training, validation and test splits.
- Three expanding-window CV folds.
- Training-only fitted preprocessing objects.
- Cleaned training targets and valid raw evaluation targets.
- LSTM history of 56 days and output of 30 days.
- Training stride 7 and evaluation stride 1.
- Unverified planned features excluded.
- Test data reserved for final evaluation.

## Schedule Retrospective

Debugging and integration required additional iterations.
Exact daily working hours were not consistently recorded.

## Technical Debt

- Full raw-to-dataset pipeline regeneration.
- Fresh-environment CI verification.
- Remaining non-critical lint findings.
- Train-validation and deployment refitting.
- Remaining CLI metadata integration.
- Full reproducibility testing.
- Aggregate Prophet evaluation.
- Model training timeouts and tuning.
- Makefile execution verification.

## Week 2 Readiness

Development datasets, preprocessing artifacts,
evaluation indices and baseline predictions are available.

Model training and comparative evaluation are next.

## Data Limitations

The project uses adapted M5 benchmark data.
Promotions are derived, festival uplift is injected,
and inventory is simulated.
Recorded sales are not unconstrained demand.

## Verification

- Local tests: 190 passed.
- Isolated tests: 186 passed, 4 skipped.
- Leakage checks: 19 passed.
- Critical Ruff checks: passed.
- Snapshot: 151 files, 6.57 MB.

The isolated snapshot reused the existing environment.
Fresh CI and complete pipeline regeneration remain unverified.
