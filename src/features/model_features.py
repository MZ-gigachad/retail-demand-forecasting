"""Model-specific feature selection and preprocessing policies."""

from src.features.registry import REGISTRY
from src.features.base import check_no_forbidden


CATEGORICAL_FEATURES = (
    "store_id",
    "product_id",
    "category",
    "department",
    "city",
    "store_type",
    "special_day",
    "festival_name_grp",
)


LEAN_FEATURES = (
    "store_id",
    "product_id",
    "category",
    "store_type",
    "day_of_week",
    "month",
    "is_weekend",
    "holiday",
    "festival_window",
    "series_age_days",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
    "rolling_std_28",
    "rolling_nonzero_share_28",
    "days_since_last_sale",
    "price",
    "discount_pct",
    "promotion",
    "promo_share_28",
    "inv_lag_1",
    "stockout_rate_28",
    "price_tier",
    "temp_normal",
    "rain_normal_7d",
)


PREPROCESSING_POLICY = {
    "catboost": {
        "numeric_scaling": "none",
        "categorical_encoding": "native",
        "categorical_missing": "__MISSING__",
        "numeric_missing": "native_nan",
        "target_scaling": "none",
    },
    "lstm": {
        "numeric_scaling": "training_only",
        "categorical_encoding": "training_vocab_embeddings",
        "unknown_category_id": 0,
        "numeric_missing": "training_fill_with_mask",
        "target_scaling": "per_series_training_only",
    },
    "prophet": {
        "numeric_scaling": "internal",
        "categorical_encoding": "exclude_raw_categories",
        "numeric_missing": "no_missing_regressors",
        "target_scaling": "internal_raw_units_input",
        "prediction_floor": 0,
    },
}


def get_feature_sets(allow_planned=False):
    """Return model feature lists from the active registry.

    Planned features are excluded by default.
    Enable them only when a valid forecast-origin plan exists
    or for explicitly labelled conditional experiments.
    """

    if not REGISTRY:
        raise ValueError(
            "Feature registry is empty. Build features first."
        )

    allowed = {"K", "H", "S"}

    if allow_planned:
        allowed.add("P")

    def eligible(model):
        return [
            name
            for name, spec in REGISTRY.items()
            if model in spec.models
            and spec.availability in allowed
        ]

    catboost_full = eligible("catboost")

    catboost_lean = [
        name
        for name in LEAN_FEATURES
        if name in catboost_full
    ]

    lstm_covariates = eligible("lstm")

    prophet_regressors = [
        name
        for name in eligible("prophet")
        if REGISTRY[name].availability in {"K", "P"}
        and name not in CATEGORICAL_FEATURES
    ]

    sets = {
        "catboost_full": catboost_full,
        "catboost_lean": catboost_lean,
        "lstm_covariates": lstm_covariates,
        "prophet_regressors": prophet_regressors,
    }

    for name, features in sets.items():

        if not features:
            raise ValueError(f"Empty feature set: {name}")

        if len(features) != len(set(features)):
            raise ValueError(f"Duplicate features: {name}")

        check_no_forbidden(features)

    return sets


def get_categorical_features(features):
    """Return categorical columns present in a feature list."""

    return [
        name
        for name in features
        if name in CATEGORICAL_FEATURES
    ]
