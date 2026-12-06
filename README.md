# Retail Demand Forecasting & Inventory Optimization Platform

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

An end-to-end machine learning platform that forecasts multi-horizon retail demand and optimizes inventory reorder points to prevent stockouts and minimize holding costs.

```
Collect ──► Clean ──► Engineer Features ──► Forecast Demand ──► Compare Models ──► Optimize Inventory ──► Visualize ──► Deploy
```

---

## Project Status

- **Status:** In Progress (4-Week Implementation Plan)
- **Current Milestone:** **Day 7 Complete (Week 1 Development Milestone)** (Data Engineering, EDA, Feature Engineering, Model-Ready Datasets, Baseline Evaluation and Leakage Verification)
- **Author:** Mohammad Mozammil Hussain

---

## Key Features

- **Multi-Model Forecasting Benchmark:**
  - *Seasonal Naive Baseline (Lag-7):* Evaluates weekly cyclical persistence on held-out window (WMAPE: 109.52%).
  - *Trailing 28-Day Mean Baseline:* Moving-window expectation without look-ahead leakage (WMAPE: 86.19%, providing the stronger benchmark).
  - *Facebook Prophet (Planned):* Additive time-series decomposition for seasonality and holiday trends.
  - *Deep Learning (LSTM) (Planned):* Sequential temporal pattern learning.
  - *CatBoost Regressor (Planned):* Feature-rich gradient boosted tabular model handling complex interactions.
- **Inventory & Supply Chain Optimization:**
  - Dynamic Safety Stock ($SS$) computation based on forecast uncertainty.
  - Automatic Reorder Point ($ROP$) calculation.
  - Simulation of stockout reduction and holding cost savings.
- **Full-Stack ML Engineering:**
  - Modular Python pipeline (`src/`) with reproducible configuration (`config.yaml`).
  - Interactive **Streamlit** dashboard for business planners.
  - High-performance **FastAPI** prediction endpoint.
  - Production containerization via **Docker**.

---

## Project Structure

```text
retail-demand-forecasting/
├── .github/workflows/        # CI automation workflows
├── .vscode/                  # Workspace settings and debugger configurations
├── data/
│   ├── raw/                  # Immutable original datasets and assembled raw dataset
│   ├── interim/              # Intermediate transformations and dimension masters
│   ├── processed/            # Cleaned data and feature-engineered datasets
│   ├── external/             # Mappings, holiday calendars, and weather telemetry
│   └── sample/               # Light sample dataset for review without raw data
├── notebooks/                # Research and exploratory Jupyter notebooks
├── src/                      # Production source package
│   ├── config.py             # Configuration loader
│   ├── utils.py              # Reproducibility seed management and logging
│   ├── data/                 # Ingestion, adaptation, simulations, and assembly
│   ├── preprocessing/        # Data cleaning and sanity validation
│   ├── features/             # Lag, rolling, and temporal feature engineering
│   ├── models/               # Prophet, LSTM, and CatBoost models
│   ├── evaluation/           # MAE, RMSE, MAPE, WMAPE evaluation metrics
│   └── optimization/         # Safety stock, ROP, inventory simulation
├── api/                      # FastAPI REST application
├── dashboard/                # Streamlit interactive dashboard
├── models/                   # Serialized model weights and artifacts
├── reports/                  # Validation reports and dataset profiles
├── docs/                     # Architecture, technical specs, and guides
│   ├── tech_spec.md
│   ├── data_dictionary.md
│   ├── data_sources.md
│   └── kpis.md
├── tests/                    # Pytest test suite
├── scripts/                  # Verification and utility scripts
├── Dockerfile                # Container deployment definition
├── requirements.txt          # Python dependency specifications
└── README.md                 # Project overview and documentation
```

---

## Quick Start

### 1. Clone & Set Up Virtual Environment

```bash
# Clone the repository
git clone <repo-url>
cd retail-demand-forecasting

# Create and activate Python 3.11 virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1    # On Linux/macOS: source .venv/bin/activate

# Upgrade pip and install dependencies
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### 2. Acquire Raw Data & Build Interim Parquet
```bash
# Acquire/download raw M5 dataset and generate SHA-256 manifest
python -m src.data.download
python -m src.data.manifest

# Run stratified sampling and build interim long dataset
python scripts/build_interim_data.py
```

### 3. Assemble Day 3 Adapted Dataset & Validate
```bash
# Run full adaptation, weather telemetry, inventory simulation, and assembly
python -m src.data.assemble

# Validate data integrity and generate markdown profile report
python -m src.data.validate_raw
```

### 4. Run Day 4 Data Cleaning & Preprocessing Pipeline
```bash
# Execute reusable cleaning pipeline, quarantine ledger, and data quality report
python -m src.preprocessing.cleaning
```

### 5. Run Day 5 Exploratory Data Analysis & Baseline Benchmarks
```bash
# Execute full EDA pipeline, generate figures, and compile summary datasets
python -m scripts.run_eda

# Inspect interactive Jupyter analysis notebook
jupyter notebook notebooks/01_data_analysis.ipynb
```

### 6. Verify Environment & Tests

```bash
# Run environment smoke test
python scripts/verify_env.py

# Run full test suite
pytest
```

### 7. Launch Dashboard & API

```bash
# Run Streamlit dashboard
streamlit run dashboard/app.py

# Run FastAPI service
uvicorn api.app:app --reload --port 8000
```

---

## Data & Benchmark Strategy

The platform implements **Option D: Hybrid Strategy** using the Kaggle **M5 Forecasting (Walmart)** benchmark schema:
- **Baseline Dynamics:** Authentic SKU-level count series capturing empirical intermittency (68.0% zero-sales cells) and weekly retail pricing.
- **Stratified Representative Portfolio:** 108 SKUs sampled across 3 super-categories (`FOODS`, `HOBBIES`, `HOUSEHOLD`) and 3 demand terciles (low/medium/high) across 10 retail stores.
- **Data Integrity:** Raw files are cataloged with SHA-256 hashes in `data/raw/m5/MANIFEST.md`. Raw benchmark data files are not tracked in Git.
- **Interim Storage:** Reshaped into daily long format with attached shelf prices in `data/interim/m5_subset_long.parquet` (2,096,280 observations).
- **Domain Adaptations (Day 3 Complete):**
  - Mapped to 10 Indian retail stores across 9 Tier-1/Tier-2 metropolitan hubs.
  - Category-based ₹ price scaling (paise precision) and COGS margins in `data/external/product_master.parquet`.
  - Derived regular reference prices and promotion flags.
  - Authentic Indian holiday calendar (`holidays` + custom festival registry) with 7-day pre-festival shopping windows.
  - Real daily weather telemetry (temperature and precipitation) fetched and cached from Open-Meteo Historical Archive.
  - Documented, switchable festival demand uplift with stochastic rounding.
  - Daily inventory on-hand, stockouts, and shortfalls simulated via periodic review $(R=7, S)$ order-up-to policy.
  - Assembled target dataset: `data/raw/retail_demand_raw.parquet` ($2,096,280$ rows $\times$ $21$ columns).
  - Lightweight preview sample committed in `data/sample/sample_sales.csv`.

---

## Documentation

- [Technical Specification](docs/tech_spec.md)
- [Data Sources & Strategy](docs/data_sources.md)
- [Data Dictionary](docs/data_dictionary.md)
- [Cleaning Principles & Decisions Log](docs/cleaning_decisions.md)
- [Business & Forecast KPIs](docs/kpis.md)
- [EDA Insights & Baseline Report](docs/eda_insights.md)
- [Day 2 Implementation Guide](docs/day2_data_collection.md)
- [Day 3 Implementation Guide](docs/day3_data_collection_and_adaptation.md)
- [Day 4 Implementation Guide](docs/day4_data_cleaning.md)

---

## License

This project is licensed under the [MIT License](LICENSE).

## Forecasting Features

The feature engineering pipeline implements 79 registered
forecasting features.

| Feature group | Count |
|---|---:|
| Time and calendar | 20 |
| Holiday and festival | 11 |
| Historical lags | 7 |
| Rolling and momentum | 13 |
| Price and promotion | 11 |
| Inventory-derived | 4 |
| Static attributes | 9 |
| External weather | 4 |
| **Total** | **79** |

### Leakage prevention

- Horizon-dependent shifting of historical observations.
- Explicit forbidden-column checks.
- Training-only fitted price references and weather normals.
- Planned features excluded from default model feature sets.
- Real-data perturbation tests at horizons 1 and 30.
- Future historical observations masked before feature generation.
- Automated feature registry and dataset consistency checks.

The default model feature sets contain 67 CatBoost full
features, 25 CatBoost lean features, 69 LSTM covariates
and 31 Prophet regressors.

See [Feature Catalog](docs/feature_catalog.md) for the
complete generated inventory.

Inventory is simulated, and recorded sales should not
be interpreted as unconstrained demand.

<!-- WEEK1_STATUS_START -->

## Week 1 Status

Data engineering and feature engineering milestones
completed locally. Model training is upcoming.

### Pipeline Architecture

Raw Data -> Cleaning -> EDA -> FeaturePipeline
-> Model-ready Datasets -> Baselines -> Leakage Checks
-> Week 2 Model Training

### Dataset Overview

| Property | Value |
|---|---|
| Clean observations | 1,669,875 |
| Store-product series | 1,080 |
| Registered features | 79 |
| Forecast horizons | 7, 14, 30 days |
| Date range | 2011-01-29 to 2016-05-22 |
| CatBoost dataset files | 12 |
| Prophet aggregate series | 44 |
| Prophet selected series | 40 |
| LSTM sample windows | 495,053 |
| Shared evaluation rows | 276,130 |
| Selected Prophet evaluation rows | 10,240 |

### Chronological Splits

| Split | Start | End |
|---|---|---|
| Training | 2011-01-29 | 2015-05-21 |
| Validation | 2015-05-22 | 2015-09-18 |
| Test | 2015-09-19 | 2016-05-15 |
| Excluded | 2016-05-16 | 2016-05-22 |

Three expanding-window CV folds are defined
within the training period.

### Leakage Safeguards

1. Horizon-shifted historical features.
2. Training-only fitted preprocessing artifacts.
3. Purged target windows across split boundaries.
4. Finalized common evaluation indices.
5. Automated poisoning, perturbation and parity checks.

Training uses cleaned sales targets.
Evaluation uses eligible raw sales targets.
Aggregate Prophet evaluation is a separate scope.

### Reproduction Commands

    make setup
    python -m src.pipeline --dry-run
    make data
    make clean
    make features
    make datasets
    make baselines
    make checks
    make docs
    make test

Windows users can invoke equivalent Python modules.

Raw M5 files and required external inputs must be
prepared before running data-dependent stages.

Only development fitting is currently supported.
Full pipeline regeneration remains unverified.

### Quality Verification

- Local tests: 190 passed.
- Isolated snapshot: 186 passed, 4 skipped.
- Leakage checks: 19 passed.
- Critical Ruff checks: passed.
- Fresh GitHub Actions verification: pending.

### Documentation

- [Technical specification](docs/tech_spec.md)
- [Dataset documentation](docs/datasets.md)
- [Feature catalog](docs/feature_catalog.md)
- [Dataset manifest](models/manifest.json)
- [Baseline metrics](reports/baseline_metrics.md)
- [Leakage report](reports/leakage_report.md)
- [Week 1 retrospective](docs/retrospective_week1.md)

### Data Statement

Adapted M5 benchmark data includes derived promotions,
injected festival uplift and simulated inventory.
Recorded sales are not unconstrained demand.
Forecasting model performance is not yet established.

<!-- WEEK1_STATUS_END -->

<!-- WEEK2_PROPHET_START -->
## Models - Prophet baseline

**Development status:** Validation baseline completed;
configuration frozen.

Prophet provides interpretable demand forecasts
across total, category, store and store-category levels.

| Component | Status |
|---|---|
| Evaluation harness | Implemented |
| Direct forecasting | 84 series |
| Rolling validation | 4 blocks |
| Hyperparameter tuning | Completed |
| Frozen configuration | Available |
| Aggregate model serialization | 44 models |
| Top-down product coverage | 1,068 series |
| Executed notebook | Available |
| LSTM and CatBoost comparison | Pending |
| Independent test evaluation | Pending |
| Production deployment | Pending |

### Validation results

| level | refit_WMAPE_pct | norefit_WMAPE_pct | baseline_WMAPE_pct |
| --- | --- | --- | --- |
| category | 13.262 | 13.3439 | 13.2734 |
| series | 73.727 | 74.931 | 69.9237 |
| store | 16.7143 | 17.8891 | 17.0349 |
| store_category | 26.3275 | 27.1307 | 26.1046 |
| total | 8.2948 | 8.2053 | 9.6941 |

Lower WMAPE is better. These are validation results,
not independent test results.

Prophet performs strongly at the total-demand level,
while individual demand remains challenging.

### Resources

- [Prophet model notes](docs/model_notes_prophet.md)
- [Prophet notebook](notebooks/03_prophet.ipynb)
- [Technical specification](docs/tech_spec.md)
- [Experiment tracking](reports/experiments.csv)
- [Frozen configuration](config.yaml)

Generated datasets and serialized models remain local.
<!-- WEEK2_PROPHET_END -->
