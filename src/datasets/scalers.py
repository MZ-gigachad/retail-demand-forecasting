
"""Training-only target scaling for LSTM forecasting."""

import numpy as np
import pandas as pd

from src.features.base import SERIES


def fit_series_scalers(train, eps=1e-3, min_obs=60):
    """Fit log1p target scalers using training observations."""

    if train.empty:
        raise ValueError("Empty scaler training dataset")

    if eps <= 0 or min_obs < 1:
        raise ValueError("Invalid scaler configuration")

    required = SERIES + ["Category", "Units_Sold"]

    missing = set(required) - set(train.columns)

    if missing:
        raise ValueError(f"Missing scaler columns: {missing}")

    t = train[required].copy()

    if t[required].isna().any().any():
        raise ValueError("Missing scaler training values")

    y = t["Units_Sold"].to_numpy(dtype="float64")

    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Invalid target values")

    t["ly"] = np.log1p(y)

    categories = t[
        SERIES + ["Category"]
    ].drop_duplicates()

    if categories.duplicated(SERIES).any():
        raise ValueError("Inconsistent series categories")

    s = (
        t.groupby(SERIES, observed=True)["ly"]
        .agg(mu="mean", sigma="std", n_train="size")
        .reset_index()
    )

    cat = (
        t.groupby("Category", observed=True)["ly"]
        .agg(cat_mu="mean", cat_sigma="std")
        .reset_index()
    )

    cat["cat_sigma"] = (
        cat["cat_sigma"].fillna(0).clip(lower=eps)
    )

    s = s.merge(
        categories,
        on=SERIES,
        validate="one_to_one",
    ).merge(
        cat,
        on="Category",
        validate="many_to_one",
    )

    weak = (
        s["n_train"].lt(min_obs)
        | s["sigma"].fillna(0).lt(eps)
    )

    s["mu"] = np.where(
        weak, s["cat_mu"], s["mu"]
    )

    s["sigma"] = np.maximum(
        np.where(weak, s["cat_sigma"], s["sigma"]),
        eps,
    )

    s["fallback_used"] = weak.astype("int8")

    global_mu = float(t["ly"].mean())

    global_sigma = float(t["ly"].std())

    if not np.isfinite(global_sigma):
        global_sigma = eps

    global_sigma = max(global_sigma, eps)

    s["global_mu"] = global_mu
    s["global_sigma"] = global_sigma

    numeric = [
        "mu", "sigma",
        "cat_mu", "cat_sigma",
        "global_mu", "global_sigma",
    ]

    if not np.isfinite(s[numeric].to_numpy()).all():
        raise ValueError("Invalid fitted scaler statistics")

    return s[
        SERIES + [
            "Category",
            "mu",
            "sigma",
            "n_train",
            "fallback_used",
            "cat_mu",
            "cat_sigma",
            "global_mu",
            "global_sigma",
        ]
    ]


def lookup_scalers(series, fitted):
    """Resolve fitted, category or global scaler statistics."""

    keys = SERIES + ["Category"]

    result = series[keys].copy()

    if result[keys].isna().any().any():
        raise ValueError("Missing scaler lookup keys")

    result = result.merge(
        fitted[keys + ["mu", "sigma", "fallback_used"]],
        on=keys,
        how="left",
        validate="many_to_one",
    )

    category = fitted[
        ["Category", "cat_mu", "cat_sigma"]
    ].drop_duplicates()

    result = result.merge(
        category,
        on="Category",
        how="left",
        validate="many_to_one",
    )

    result["scaler_source"] = np.where(
        result["fallback_used"].eq(1),
        "category",
        "series",
    )

    unseen = result["mu"].isna()

    result.loc[unseen, "scaler_source"] = "category"

    result["mu"] = result["mu"].fillna(result["cat_mu"])
    result["sigma"] = result["sigma"].fillna(result["cat_sigma"])

    unknown_category = result["mu"].isna()

    result.loc[
        unknown_category, "scaler_source"
    ] = "global"

    result["mu"] = result["mu"].fillna(
        fitted["global_mu"].iloc[0]
    )

    result["sigma"] = result["sigma"].fillna(
        fitted["global_sigma"].iloc[0]
    )

    return result[
        keys + ["mu", "sigma", "scaler_source"]
    ]


def scale(y, mu, sigma):
    """Transform sales into standardized log space."""

    return (
        np.log1p(np.asarray(y, dtype="float64")) - mu
    ) / sigma


def unscale(z, mu, sigma):
    """Restore predictions to nonnegative sales units."""

    return np.maximum(
        np.expm1(np.asarray(z, dtype="float64") * sigma + mu),
        0,
    )
