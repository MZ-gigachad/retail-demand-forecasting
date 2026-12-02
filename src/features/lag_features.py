"""Horizon-aware demand lag features."""

from numbers import Integral

import pandas as pd

from src.config import TARGET_COL
from src.features.base import SERIES
from src.features.registry import register


def add_lag_features(
    df: pd.DataFrame,
    cfg: dict,
    offset: int,
) -> pd.DataFrame:
    """Add historical demand features to a prepared frame."""

    if (
        isinstance(offset, bool)
        or not isinstance(offset, Integral)
        or offset < 0
    ):
        raise ValueError("Offset must be a non-negative integer")

    lags = cfg["lags"]

    if not lags or any(
        isinstance(k, bool)
        or not isinstance(k, Integral)
        or k < 1
        for k in lags
    ):
        raise ValueError("Lags must be positive integers")

    if len(set(lags)) != len(lags):
        raise ValueError("Duplicate configured lags")

    data = df.copy()

    g = data.groupby(
        SERIES,
        sort=False,
        observed=True,
    )[TARGET_COL]

    models = ("catboost", "lstm")

    for k in lags:

        shift_days = k + offset
        name = f"lag_{k}"

        data[name] = g.shift(
            shift_days
        ).astype("float32")

        register(
            name=name,
            group="lag",
            availability="H",
            horizon_shifted=True,
            warmup_days=shift_days,
            models=models,
            description=(
                f"Units sold {shift_days} days earlier."
            ),
        )

    weekly_lags = [7, 14, 21, 28]

    if all(k in lags for k in weekly_lags):

        four = [
            f"lag_{k}" for k in weekly_lags
        ]

        values = data[four]

        complete = values.notna().all(axis=1)

        data["same_dow_mean_4w"] = (
            values.mean(
                axis=1,
                skipna=False,
            ).astype("float32")
        )

        data["same_dow_nonzero_4w"] = (
            values.gt(0)
            .sum(axis=1)
            .astype("float32")
            .where(complete)
        )

        register(
            name="same_dow_mean_4w",
            group="lag",
            availability="H",
            horizon_shifted=True,
            warmup_days=28 + offset,
            models=models,
            description=(
                "Mean of four horizon-shifted weekly lags. "
                "Weekday alignment depends on offset."
            ),
        )

        register(
            name="same_dow_nonzero_4w",
            group="lag",
            availability="H",
            horizon_shifted=True,
            warmup_days=28 + offset,
            models=models,
            description=(
                "Count of positive sales among four "
                "horizon-shifted weekly lags."
            ),
        )

    return data
