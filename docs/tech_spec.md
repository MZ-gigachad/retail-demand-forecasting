# Technical Specification — Retail Demand Forecasting & Inventory Optimization Platform

**Author:** Md Hussain  
**Date:** October 2026  
**Version:** 1.0 (Day 1 Milestone)  
**Status:** Approved for Implementation

---

## 1. Overview
### 1.1 Problem Statement
Retailers face significant challenges in accurately balancing stock levels. Under-forecasting results in lost sales, stockouts, and dissatisfied customers, while over-forecasting leads to high carrying costs, working capital lock-in, and inventory depreciation or spoilage. Traditional heuristic approaches (e.g., simple moving averages or static safety stocks) fail to capture seasonal cycles, price elasticity, promotional spikes, and holiday effects.

### 1.2 Project Goal & Value Proposition
This platform delivers an end-to-end machine learning system that transforms raw historical sales, calendar data, promotions, and external environmental factors into accurate multi-horizon demand forecasts, actionable inventory reorder policies, and executive dashboards.

### 1.3 Target Audience
- **Retail Merchandisers & Planners:** Multi-horizon demand forecasts for replenishment planning.
- **Supply Chain & Inventory Managers:** Automated calculation of Reorder Points (ROP) and safety stock buffers.
- **Executive & Portfolio Audience:** Demonstration of production-grade ML engineering, clean architecture, reproducible pipelines, and interactive deployment.

---

## 2. Scope

### 2.1 In Scope (Must Have)
- **Data Engineering Pipeline:** Ingestion, cleaning, calendar alignment, feature store, and zero-leakage splitters.
- **Forecasting Models:**
  1. *Seasonal Naive Baseline* (Same day last week / last period).
  2. *Facebook Prophet* (Additive decomposition baseline).
  3. *Deep Learning (LSTM)* (Sequential temporal dynamics).
  4. *Gradient Boosted Decision Trees (CatBoost)* (Feature-rich tabular regression champion).
- **Evaluation Framework:** Multi-metric benchmarking (MAE, RMSE, MAPE, WMAPE, Bias) with temporal cross-validation.
- **Inventory Optimization Module:** Automated Safety Stock, Reorder Point, and stockout simulation.
- **Interactive UI & Dashboard:** Streamlit application featuring scenario planning and SKU exploration.
- **FastAPI Endpoint:** RESTful inference endpoint for real-time predictions.
- **Containerization & Deployment:** Dockerized configuration ready for cloud hosting.

### 2.2 Should Have (Secondary / Week 3–4)
- Automated hyperparameter tuning (Optuna).
- SHAP model explainability in the dashboard.
- Revenue simulation under varying discount campaigns.

### 2.3 Out of Scope / Future Roadmap
- Distributed streaming ingestion (Apache Kafka / Flink).
- Multi-cloud enterprise orchestration (Airflow DAGs in production).
- Continuous online automated retraining.

---

## 3. Data Architecture

### 3.1 Data Sources & Licensing
- Primary dataset: M5 Forecasting benchmark, adapted to an Indian retail scenario.
- Store and product attributes are adapted benchmark attributes.
- Festival uplift is injected, promotions are derived from prices, and inventory is simulated.
- Weather uses cached Open-Meteo data or synthetic fallback.

### 3.2 Granularity & Time Horizons
- **Granularity:** Daily aggregated demand per Store-Product pair (`Date` $\times$ `Store_ID` $\times$ `Product_ID`).
- **History Length:** 2011-01-29 to 2016-05-22, with series-specific launch dates.
- **Target Variable:** `Units_Sold` (integer or continuous quantity sold).

---

## 4. Forecasting Definition & Feature Strategy

### 4.1 Forecasting Configuration

- Prediction target: Units_Sold.
- Forecast horizons: 7, 14 and 30 days.
- Strategy B: Direct forecasting with horizon buckets.
- Horizon 7 model: forecast days 1-7.
- Horizon 14 model: forecast days 8-14.
- Horizon 30 model: forecast days 15-30.
- Offset = horizon - 1.
- Historical features at date t may only use observations through t-horizon.
- This avoids recursive error accumulation but sacrifices some recent information for early days within each bucket.

### 4.2 EDA Justification

- Intermittent and lumpy demand accounts for 93.15% of series.
- Seasonal naive baseline WMAPE: 109.52%.
- Trailing 28-day mean baseline WMAPE: 86.19%.
- Rolling statistics and intermittency features are therefore important candidates.
- Both baselines must be retained for future evaluation.

### 4.3 Feature Engineering Groups

1. Time and cyclical calendar features.
2. Holiday and festival features.
3. Horizon-shifted demand lags.
4. Past-only rolling and momentum statistics.
5. Planned price and promotion features.
6. Lagged inventory and stockout features.
7. Static store and product attributes.
8. Training-fitted weather climatology and lagged anomalies.

### 4.4 Leakage Prevention

- K: Known-future features.
- P: Planned features requiring an explicit forecast scenario.
- H: History-only features shifted by the forecast horizon.
- S: Static attributes known at forecast time.
- Learned statistics and transformations must be fitted on training data only.
- Same-day target-derived columns and cleaning flags are forbidden.
- Final temporal split dates will be confirmed on Day 7.
- Final model selection must use validation results, not test results.

---

## 5. Model Selection & Architecture

| Model | Category | Primary Role | Justification |
|---|---|---|---|
| **Seasonal Naive** | Heuristic Baseline | Lower Benchmark | Baseline anchor ($y_{t} = y_{t-7}$) to prove ML adds tangible commercial value. |
| **Prophet** | Additive Decomposition | Interpretability Baseline | Fast decomposition of yearly, weekly seasonality and holiday regressors per category. |
| **LSTM** | Recurrent Neural Network | Deep Temporal Sequence | Captures long-range non-linear temporal dependencies across consecutive sequences. |
| **CatBoost** | Gradient Boosted Trees | High-Performance Champion | Superior native handling of categorical features (`Store_ID`, `Category`), robust against overfitting, and high inference speed. |

---

## 6. Evaluation Framework

Models are evaluated on the held-out 60-day test window:
- **Primary Metric:** WMAPE (Weighted Mean Absolute Percentage Error) — robust to intermittent zero-demand periods.
- **Secondary Metrics:** MAE, RMSE, Forecast Bias.
- **Selection Criteria:** Champion model selected using validation WMAPE and inference latency. The held-out test set is reserved for final unbiased evaluation.

---

## 7. Business Logic & Inventory Optimization

1. **Safety Stock ($SS$):**
   $$SS = Z_{\alpha} \times \sigma_{e} \times \sqrt{L}$$
   Where $Z_{0.95} = 1.645$ (95% service level), $\sigma_{e}$ is the standard deviation of forecast error, and $L = 7$ days lead time.
2. **Reorder Point ($ROP$):**
   $$ROP = (\hat{D}_{\text{daily}} \times L) + SS$$
3. **Stockout Risk Trigger:** Flagged whenever current on-hand inventory falls below $ROP$.
4. **Projected Revenue:** Computed as $\hat{Y}_{t} \times \text{Price}_{t} \times (1 - \text{Discount}_{t})$.

---

## 8. System Architecture & Directory Layout

```
retail-demand-forecasting/
├── .github/workflows/ci.yml       # Continuous integration
├── .vscode/settings.json          # Editor & linter configuration
├── data/                          # Data layers (raw, interim, processed, external)
├── notebooks/                     # Exploratory analysis & prototyping
├── src/                           # Production source modules
│   ├── config.py                  # Central configuration
│   ├── utils.py                   # Reproducibility seeds and loggers
│   ├── data/                      # Data loaders and generators
│   ├── preprocessing/             # Cleaning and transformation pipelines
│   ├── features/                  # Feature engineering pipeline
│   ├── models/                    # Model wrappers (Prophet, LSTM, CatBoost)
│   ├── evaluation/                # Metrics calculation and reporting
│   └── optimization/              # Safety stock, ROP, inventory logic
├── api/app.py                     # FastAPI prediction service
├── dashboard/app.py               # Streamlit interactive application
├── models/                        # Serialized artifacts (.cbm, .h5, scalers)
├── reports/figures/               # Visual outputs and plots
├── docs/                          # Technical specifications and documentation
├── tests/                         # Pytest test suite
├── scripts/verify_env.py          # Environment verification smoke test
├── Dockerfile                     # Container deployment image
├── requirements.txt               # Pinned Python package dependencies
└── README.md                      # Project documentation and quickstart
```

---

## 9. Deployment Strategy
- **Containerization:** Self-contained Docker image built on `python:3.11-slim`.
- **API Service:** FastAPI with Pydantic validation schemas running via Uvicorn.
- **Dashboard:** Streamlit UI deployed for interactive demand forecasting and inventory simulation.

---

## 10. Testing Strategy
- **Unit Tests:** Configuration validation, metric computations, seed setting.
- **Data Integrity Tests:** No duplicate keys, non-negative target values, monotonic timestamps.
- **Leakage Prevention Tests:** Verification that lag windows do not overlap with forecast horizon test targets.
- **CI Pipeline:** Automated execution via GitHub Actions on PRs to `main` and `dev`.

---

## 11. Assumptions & Limitations
- Assumes historical demand equals historical sales (unobserved stockouts are flagged as potential censored demand).
- Assumes supplier replenishment lead time is relatively stable (nominal 7 days).
- Extreme black swan events (e.g. global pandemic disruptions) are treated as anomalies via robust scaling.

---

## 12. Milestones & Timeline

| Phase | Milestone | Deliverable |
|---|---|---|
| **Week 1** | M1: Project Setup & Baseline Data | Environment verified, clean datasets, EDA, feature pipeline |
| **Week 2** | M2: Model Development | Prophet, LSTM, CatBoost trained and benchmarked |
| **Week 3** | M3: Productization | Inventory optimization module, FastAPI backend, Streamlit dashboard |
| **Week 4** | M4: Final Hardening & Polish | End-to-end testing, Docker validation, final documentation |

## Day 6 Feature Engineering Handover

### Forecasting strategy

Strategy B uses direct horizon buckets:

| Model horizon | Forecast days |
|---|---|
| 7 | 1-7 |
| 14 | 8-14 |
| 30 | 15-30 |

Historical features use observations through t-h.
For lag_k, the offset is h-1.

### Feature availability

- K: Known calendar information or training-fitted normals.
- P: Planned or conditional future business information.
- H: Horizon-shifted historical observations.
- S: Static metadata or training-fitted references.

The default model feature sets exclude P-class features.

### Future-frame requirements

- Each series must reach the forecast origin.
- Future target, inventory, stockout and actual weather
  observations must remain missing.
- Future business plans must have valid keys and values.
- Without a supplied plan, use the last regular price
  and a no-promotion scenario.
- Plan availability at the forecast origin must be
  verified before enabling planned features.
- Forward-looking promotion features require additional
  plan coverage.
- Fitted references must use data no later than the
  applicable training cutoff and forecast origin.

### EDA and feature cross-check

| EDA finding | Feature response |
|---|---|
| Weekly sales patterns | Calendar cycles and weekly lags |
| Intermittent and lumpy sales | Nonzero share and days since last sale |
| Changing sales levels | Rolling means and exponentially weighted means |
| Festival and calendar effects | Festival windows and special-day features |
| Price and promotion associations | Conditional business features |
| Simulated inventory patterns | Horizon-shifted inventory features |
| Weather associations | Training-fitted normals and lagged weather |

These relationships are descriptive rather than causal.
Feature usefulness must be evaluated during model development.

### Day 7 TODO

- Finalise forecast horizons and bucket boundaries.
- Finalise chronological train, validation and test splits.
- Handle forward-looking feature coverage.
- Define model-specific warm-up and missing-value policies.
- Fit and save training-only scalers, encoders and climatology.
- Build the Prophet, LSTM and CatBoost model-ready datasets.
- Save model feature lists and preprocessing artifacts.
- Run final dataset leakage and consistency checks.
- Tag v0.1-week1 after successful completion.
