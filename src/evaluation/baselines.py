
"""Horizon-aware rolling-origin forecasting baselines."""

import numpy as np
import pandas as pd

SERIES = ["Store_ID", "Product_ID"]
KEYS = ["Date"] + SERIES

BASELINE_NAMES = [
    "seasonal_naive",
    "trailing_mean_28",
    "same_dow_mean_4w",
]


def _validate_horizon(h):
    if not isinstance(h, (int, np.integer)) or h < 1:
        raise ValueError("Invalid horizon")


def _prepare(df):
    required = KEYS + ["Units_Sold"]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df.empty:
        raise ValueError("Empty baseline input")

    result = df.copy()
    result["Date"] = pd.to_datetime(result["Date"])

    if result[KEYS].isna().any().any():
        raise ValueError("Missing baseline keys")

    if result.duplicated(KEYS).any():
        raise ValueError("Duplicate baseline keys")

    result = result.sort_values(
        SERIES + ["Date"]
    ).reset_index(drop=True)

    gaps = (
        result.groupby(SERIES, observed=True)["Date"]
        .diff()
        .dropna()
    )

    if not gaps.eq(pd.Timedelta(days=1)).all():
        raise ValueError("Non-contiguous series")

    y = result["Units_Sold"].to_numpy(dtype="float64")

    if not np.isfinite(y).all() or np.any(y < 0):
        raise ValueError("Invalid baseline target")

    return result


def seasonal_naive(df, h):
    _validate_horizon(h)

    k = 7 * ((h + 6) // 7)

    return df.groupby(
        SERIES, observed=True
    )["Units_Sold"].shift(k)


def trailing_mean(df, h, w=28):
    _validate_horizon(h)

    if w < 1:
        raise ValueError("Invalid rolling window")

    shifted = df.groupby(
        SERIES, observed=True
    )["Units_Sold"].shift(h)

    return shifted.groupby(
        [df[c] for c in SERIES],
        observed=True,
    ).transform(
        lambda x: x.rolling(w, min_periods=w).mean()
    )


def same_dow_mean(df, h):
    _validate_horizon(h)

    k = 7 * ((h + 6) // 7)

    grouped = df.groupby(
        SERIES, observed=True
    )["Units_Sold"]

    values = pd.concat(
        [grouped.shift(k + 7 * i) for i in range(4)],
        axis=1,
    )

    return values.mean(axis=1, skipna=False)


def build_baselines(df, h):
    frame = _prepare(df)

    frame["seasonal_naive"] = seasonal_naive(frame, h)

    frame["trailing_mean_28"] = trailing_mean(
        frame, h, 28
    )

    frame["same_dow_mean_4w"] = same_dow_mean(frame, h)

    return frame
