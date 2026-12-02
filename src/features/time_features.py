"""Calendar and cyclical forecasting features."""

import numpy as np
import pandas as pd

from src.features.base import SERIES
from src.features.registry import register
from src.config import DATE_COL


def add_time_features(
    df: pd.DataFrame,
    cfg: dict,
    global_start=None,
    launch_dates=None,
) -> pd.DataFrame:
    """Add known-future calendar features to a prepared frame."""

    data = df.copy()
    d = data[DATE_COL]

    data["day"] = d.dt.day.astype("int8")
    data["week"] = d.dt.isocalendar().week.astype("int8")
    data["month"] = d.dt.month.astype("int8")
    data["quarter"] = d.dt.quarter.astype("int8")
    data["year"] = d.dt.year.astype("int16")
    data["day_of_week"] = d.dt.dayofweek.astype("int8")
    data["day_of_year"] = d.dt.dayofyear.astype("int16")

    data["week_of_month"] = (
        (data["day"] - 1) // 7 + 1
    ).astype("int8")

    data["is_weekend"] = (
        data["day_of_week"] >= 5
    ).astype("int8")

    data["is_month_start"] = (
        d.dt.is_month_start.astype("int8")
    )

    data["is_month_end"] = (
        d.dt.is_month_end.astype("int8")
    )

    data["days_in_month"] = (
        d.dt.days_in_month.astype("int8")
    )

    descriptions = {
        "day": "Calendar day of month.",
        "week": "ISO week of year.",
        "month": "Calendar month.",
        "quarter": "Calendar quarter.",
        "year": "Calendar year.",
        "day_of_week": "Monday zero through Sunday six.",
        "day_of_year": "Calendar day of year.",
        "week_of_month": "Seven-day block within month.",
        "is_weekend": "Saturday or Sunday indicator.",
        "is_month_start": "First calendar day of month.",
        "is_month_end": "Last calendar day of month.",
        "days_in_month": "Number of days in calendar month.",
    }

    if cfg["cyclical"]:

        cycles = {
            "dow": 2 * np.pi * data["day_of_week"] / 7,
            "month": 2 * np.pi * (data["month"] - 1) / 12,
            "doy": 2 * np.pi * data["day_of_year"] / 365.25,
        }

        for prefix, angle in cycles.items():
            sin_name = f"{prefix}_sin"
            cos_name = f"{prefix}_cos"

            data[sin_name] = np.sin(angle).astype("float32")
            data[cos_name] = np.cos(angle).astype("float32")

            descriptions[sin_name] = (
                f"Sine encoding of {prefix} cycle."
            )
            descriptions[cos_name] = (
                f"Cosine encoding of {prefix} cycle."
            )

    if launch_dates is None:
        launch = data.groupby(
            SERIES,
            observed=True,
            sort=False,
        )[DATE_COL].transform("min")
    else:
        keys = pd.MultiIndex.from_frame(data[SERIES])

        launch = pd.Series(
            launch_dates.reindex(keys).to_numpy(),
            index=data.index,
        )

        launch = pd.to_datetime(launch)

        if launch.isna().any():
            raise ValueError("Missing series launch dates")

    if global_start is None:
        global_start = d.min()

    global_start = pd.Timestamp(global_start)

    data["series_age_days"] = (
        d - launch
    ).dt.days.astype("int32")

    data["trend_index"] = (
        d - global_start
    ).dt.days.astype("int32")

    if (data["series_age_days"] < 0).any():
        raise ValueError("Date precedes series launch")

    if (data["trend_index"] < 0).any():
        raise ValueError("Date precedes global start")

    descriptions["series_age_days"] = (
        "Days since known series launch."
    )

    descriptions["trend_index"] = (
        "Days since fixed global start date."
    )

    for name, description in descriptions.items():

        models = ("prophet", "lstm", "catboost")

        if name in {"year", "trend_index"}:
            models = ("prophet", "lstm")

        register(
            name=name,
            group="time",
            availability="K",
            horizon_shifted=False,
            warmup_days=0,
            models=models,
            description=description,
        )

    return data
