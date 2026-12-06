# Prophet validation diagnostics

## Evaluation protocol

Four rolling origins; 84 series per origin.
All metrics use raw recorded sales.
Held-out test targets were not loaded.

## Performance against statistical baselines

- category: Prophet WMAPE 14.50%; best baseline same_dow_mean_4w 13.27%.
- series: Prophet WMAPE 77.23%; best baseline trailing_mean_28 69.92%.
- store: Prophet WMAPE 16.88%; best baseline same_dow_mean_4w 17.03%.
- store_category: Prophet WMAPE 26.72%; best baseline same_dow_mean_4w 26.10%.
- total: Prophet WMAPE 8.95%; best baseline same_dow_mean_4w 9.69%.

## Weekly and yearly components

- total (total): weekly peak Saturday, trough Wednesday; weekly amplitude 339.255, yearly amplitude 161.677.
- category (cat:Grocery & Food): weekly peak Saturday, trough Wednesday; weekly amplitude 158.521, yearly amplitude 137.338.
- store (store:STORE_001): weekly peak Saturday, trough Thursday; weekly amplitude 53.444, yearly amplitude 22.667.
- store_category (sc:STORE_001|Grocery & Food): weekly peak Saturday, trough Tuesday; weekly amplitude 29.364, yearly amplitude 13.367.
- series (STORE_001|PROD_0019): weekly peak Saturday, trough Thursday; weekly amplitude 2.136, yearly amplitude 1.749.

## Uncertainty coverage

- category: 84.17% empirical coverage against nominal 90%.
- series: 87.69% empirical coverage against nominal 90%.
- store: 85.33% empirical coverage against nominal 90%.
- store_category: 84.69% empirical coverage against nominal 90%.
- total: 88.33% empirical coverage against nominal 90%.

## Strengths and limitations

- Prophet is competitive for total and store demand.
- Individual demand remains difficult; compare demand classes.
- All five levels under-cover their nominal intervals.
- Negative forecasts require clipping at zero.
- Residual ACF is calculated within each series.
- Component plots use one representative per level.
- Holiday uplift was injected during data preparation.
- Holiday components are not causal evidence.
- Promotion and price regressors are excluded from this variant.
- Event residual analysis is retrospective, not a model input.
- Day 5 EDA comparison requires visual review.
- Final interval calibration is deferred to Day 14.

## Implications for LSTM and CatBoost

Evaluate intermittent-demand behavior, calendar features,
recent-history signals, suitable count losses, and bias.
Use matched validation rows for all model comparisons.
