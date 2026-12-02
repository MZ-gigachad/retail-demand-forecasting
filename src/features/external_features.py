"""Leakage-aware weather features using fitted seasonal climatology."""

from numbers import Integral

import numpy as np
import pandas as pd

from src.features.registry import register


WEATHER_COLS = ["Temperature", "Rainfall_mm"]


def _daily_weather(df):
    """Extract one weather observation per city and date."""

    required = ["City", "Date"] + WEATHER_COLS

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing weather columns: {missing}")

    daily = df[required].copy()
    daily["Date"] = pd.to_datetime(daily["Date"])

    if daily[["City", "Date"]].isna().any().any():
        raise ValueError("Missing city or date")

    for col in WEATHER_COLS:
        daily[col] = pd.to_numeric(daily[col], errors="raise")

        if np.isinf(daily[col]).any():
            raise ValueError(f"Infinite values in {col}")

    if daily["Rainfall_mm"].dropna().lt(0).any():
        raise ValueError("Negative rainfall")

    grouped = daily.groupby(
        ["City", "Date"],
        observed=True,
        sort=True,
    )

    conflicts = grouped[WEATHER_COLS].nunique()

    if conflicts.gt(1).any().any():
        raise ValueError("Conflicting weather for same city/date")

    daily = grouped[WEATHER_COLS].first().reset_index()

    return daily


def _seasonal_day(dates):
    """Map month/day onto a fixed 366-day leap-year calendar."""

    dates = pd.to_datetime(dates)

    reference = pd.to_datetime({
        "year": np.full(len(dates), 2000),
        "month": dates.dt.month.to_numpy(),
        "day": dates.dt.day.to_numpy(),
    })

    return reference.dt.dayofyear.to_numpy()


def _smooth_circular(values, window=15):
    """Interpolate missing days and smooth across year boundaries."""

    values = np.asarray(values, dtype=np.float64)

    valid = np.isfinite(values)

    if not valid.any():
        raise ValueError("No valid climatology observations")

    days = np.arange(1, 367)

    filled = np.interp(
        days,
        days[valid],
        values[valid],
        period=366,
    )

    half = window // 2

    padded = np.pad(
        filled,
        (half, half),
        mode="wrap",
    )

    return np.convolve(
        padded,
        np.ones(window) / window,
        mode="valid",
    )


def fit_climatology(df, fit_end):
    """Fit city-level weather normals using training data only."""

    cutoff = pd.Timestamp(fit_end)

    if pd.isna(cutoff):
        raise ValueError("A valid fit_end is required")

    dates = pd.to_datetime(df["Date"])

    train = df.loc[dates <= cutoff]

    if train.empty:
        raise ValueError("No weather observations before cutoff")

    daily = _daily_weather(train)

    daily["seasonal_day"] = _seasonal_day(daily["Date"])

    frames = []

    for city, group in daily.groupby("City", observed=True):

        normals = (
            group.groupby("seasonal_day")[WEATHER_COLS]
            .mean()
            .reindex(range(1, 367))
        )

        temp = _smooth_circular(
            normals["Temperature"].to_numpy()
        )

        rain = _smooth_circular(
            normals["Rainfall_mm"].to_numpy()
        )

        frames.append(pd.DataFrame({
            "City": city,
            "seasonal_day": np.arange(1, 367),
            "temp_normal": temp.astype("float32"),
            "rain_normal_daily": rain.astype("float32"),
            "fit_end": cutoff,
        }))

    if not frames:
        raise ValueError("No city climatology fitted")

    return pd.concat(frames, ignore_index=True)


def add_weather_features(df, cfg, climatology, offset=0):
    """Add seasonal normals and horizon-safe historical weather."""

    if (
        isinstance(offset, bool)
        or not isinstance(offset, Integral)
        or offset < 0
    ):
        raise ValueError("offset must be a non-negative integer")

    mode = cfg.get(
        "weather_mode",
        "climatology_plus_lagged_anomaly",
    )

    if mode != "climatology_plus_lagged_anomaly":
        raise ValueError(f"Unsupported weather mode: {mode}")

    if cfg.get("use_economic_indicators", False):
        raise ValueError("Economic indicators are not implemented")

    h = 1 + int(offset)

    required = [
        "City",
        "seasonal_day",
        "temp_normal",
        "rain_normal_daily",
        "fit_end",
    ]

    missing = set(required) - set(climatology.columns)

    if missing:
        raise ValueError(f"Invalid climatology: {missing}")

    if (
        climatology["fit_end"].isna().any()
        or climatology["fit_end"].nunique() != 1
    ):
        raise ValueError("Invalid climatology fit cutoff")

    if climatology.duplicated(
        ["City", "seasonal_day"]
    ).any():
        raise ValueError("Duplicate climatology keys")

    normal_lookup = climatology.set_index(
        ["City", "seasonal_day"]
    )

    daily = _daily_weather(df)

    frames = []

    for city, group in daily.groupby("City", observed=True):

        group = group.set_index("Date").sort_index()

        full_dates = pd.date_range(
            group.index.min(),
            group.index.max(),
            freq="D",
        )

        group = group.reindex(full_dates)
        group.index.name = "Date"

        seasonal_day = _seasonal_day(
            pd.Series(full_dates)
        )

        keys = pd.MultiIndex.from_arrays(
            [
                np.repeat(city, len(full_dates)),
                seasonal_day,
            ],
            names=["City", "seasonal_day"],
        )

        normals = normal_lookup.reindex(keys)

        if normals[
            ["temp_normal", "rain_normal_daily"]
        ].isna().any().any():
            raise ValueError(f"Missing climatology for {city}")

        temp_normal = normals["temp_normal"].to_numpy()
        rain_normal = normals["rain_normal_daily"].to_numpy()

        # Seasonal rainfall over target day and previous six days.
        # Calendar lookup also supports the first dataset date.
        normal_rain_7d = np.zeros(len(full_dates))

        for lag in range(7):

            previous_days = _seasonal_day(
                pd.Series(
                    full_dates - pd.Timedelta(days=lag)
                )
            )

            previous_keys = pd.MultiIndex.from_arrays(
                [
                    np.repeat(city, len(full_dates)),
                    previous_days,
                ],
                names=["City", "seasonal_day"],
            )

            normal_rain_7d += normal_lookup.reindex(
                previous_keys
            )["rain_normal_daily"].to_numpy()

        group["City"] = city
        group["temp_normal"] = temp_normal
        group["rain_normal_7d"] = normal_rain_7d

        anomaly = group["Temperature"] - temp_normal

        group["temp_anomaly_lag"] = anomaly.shift(h)

        group["rain_7d_lag"] = (
            group["Rainfall_mm"]
            .shift(h)
            .rolling(7, min_periods=7)
            .sum()
        )

        frames.append(group.reset_index())

    feature_cols = [
        "temp_normal",
        "rain_normal_7d",
        "temp_anomaly_lag",
        "rain_7d_lag",
    ]

    weather = pd.concat(
        frames,
        ignore_index=True,
    ).set_index(["City", "Date"])

    out = df.copy()

    keys = pd.MultiIndex.from_arrays(
        [
            out["City"],
            pd.to_datetime(out["Date"]),
        ],
        names=["City", "Date"],
    )

    matched = weather.reindex(keys)

    for col in feature_cols:
        out[col] = matched[col].to_numpy(dtype="float32")

    if out[
        ["temp_normal", "rain_normal_7d"]
    ].isna().any().any():
        raise ValueError("Missing seasonal weather normals")

    if np.isinf(out[feature_cols].to_numpy()).any():
        raise ValueError("Infinite weather features")

    specs = [
        (
            "temp_normal",
            "K",
            0,
            ("prophet", "lstm", "catboost"),
            "Training-fitted seasonal city temperature normal",
        ),
        (
            "rain_normal_7d",
            "K",
            0,
            ("prophet", "lstm", "catboost"),
            "Training-fitted seven-day seasonal rainfall total",
        ),
        (
            "temp_anomaly_lag",
            "H",
            h,
            ("lstm", "catboost"),
            "Temperature anomaly observed by forecast origin",
        ),
        (
            "rain_7d_lag",
            "H",
            h + 6,
            ("lstm", "catboost"),
            "Seven-day observed rainfall ending at forecast origin",
        ),
    ]

    for name, availability, warmup, models, description in specs:

        register(
            name=name,
            group="external",
            availability=availability,
            horizon_shifted=(availability == "H"),
            warmup_days=warmup,
            models=models,
            description=description,
        )

    return out
