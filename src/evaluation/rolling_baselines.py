"""Origin-aligned and legacy bucketed baseline forecasts."""

import numpy as np
import pandas as pd

from src.evaluation.backtest import (
    KEY,
    SERIES,
    add_lead_time,
    normalize_keys,
)
from src.evaluation.baselines import BASELINE_NAMES


def origin_aligned_baselines(history, index, blocks):
    """Forecast every block using observations available at its origin."""
    index = normalize_keys(index)
    index = add_lead_time(index, blocks)

    if not index["split"].eq("val").all():
        raise PermissionError("Only validation baselines enabled")

    history = normalize_keys(history)

    frames = []

    for block in blocks:
        origin = pd.Timestamp(block["origin"])

        required = index.loc[
            index["block"].eq(block["block"])
        ].copy()

        if required.empty:
            continue

        observed = history.loc[
            history["Date"].between(
                origin - pd.Timedelta(days=27),
                origin,
            ),
            KEY + ["Units_Sold"],
        ].copy()

        eligible = required[SERIES].drop_duplicates()

        observed = observed.merge(
            eligible,
            on=SERIES,
            how="inner",
            validate="many_to_one",
        )

        counts = observed.groupby(
            SERIES, observed=True
        ).size()

        if len(counts) != len(eligible) or not counts.eq(28).all():
            raise ValueError(
                f"Incomplete baseline history at {origin}"
            )

        values = observed["Units_Sold"].to_numpy(
            dtype="float64"
        )

        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Invalid historical sales")

        observed["dow"] = observed["Date"].dt.dayofweek

        trailing = observed.groupby(
            SERIES, observed=True
        )["Units_Sold"].mean().rename(
            "trailing_mean_28"
        ).reset_index()

        same_dow = observed.groupby(
            SERIES + ["dow"],
            observed=True,
        )["Units_Sold"].mean().rename(
            "same_dow_mean_4w"
        ).reset_index()

        last_week = observed.loc[
            observed["Date"].gt(
                origin - pd.Timedelta(days=7)
            )
        ]

        last_week = last_week[
            SERIES + ["dow", "Units_Sold"]
        ].rename(
            columns={"Units_Sold": "seasonal_naive"}
        )

        required["dow"] = required["Date"].dt.dayofweek

        required = required.merge(
            trailing,
            on=SERIES,
            validate="many_to_one",
            how="left",
        )

        required = required.merge(
            same_dow,
            on=SERIES + ["dow"],
            validate="many_to_one",
            how="left",
        )

        required = required.merge(
            last_week,
            on=SERIES + ["dow"],
            validate="many_to_one",
            how="left",
        )

        required = required.drop(columns="dow")

        required["forecast_origin"] = origin

        frames.append(required)

    if not frames:
        raise ValueError("No baseline forecasts generated")

    result = pd.concat(frames, ignore_index=True)

    result = normalize_keys(result)

    if len(result) != len(index):
        raise ValueError("Baseline coverage mismatch")

    values = result[BASELINE_NAMES].to_numpy(
        dtype="float64"
    )

    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid baseline predictions")

    return result.sort_values(KEY).reset_index(drop=True)


def bucketed_legacy_baselines(index, horizon_frames, blocks):
    """Convert fixed-horizon baselines into lead-time buckets."""
    index = normalize_keys(index)
    index = add_lead_time(index, blocks)

    if not index["split"].eq("val").all():
        raise PermissionError("Only validation baselines enabled")

    frames = []

    for horizon in (7, 14, 30):
        required = index.loc[
            index["h_model"].eq(horizon)
        ].copy()

        if required.empty:
            continue

        source = normalize_keys(horizon_frames[horizon])

        if not source["split"].eq("val").all():
            raise PermissionError("Unexpected baseline split")

        if not source["horizon"].eq(horizon).all():
            raise ValueError("Incorrect source horizon")

        source["forecast_origin"] = pd.to_datetime(
            source["forecast_origin"]
        )

        expected = source["Date"] - pd.Timedelta(
            days=horizon
        )

        if not source["forecast_origin"].eq(expected).all():
            raise ValueError("Incorrect source forecast origin")

        required = required.merge(
            source[
                KEY + ["forecast_origin"] + BASELINE_NAMES
            ],
            on=KEY,
            how="left",
            validate="one_to_one",
            indicator=True,
        )

        if not required["_merge"].eq("both").all():
            raise ValueError("Missing legacy baseline predictions")

        required = required.drop(columns="_merge")

        if not required["forecast_origin"].le(
            required["origin"]
        ).all():
            raise ValueError("Baseline uses future observations")

        frames.append(required)

    if not frames:
        raise ValueError("No legacy baseline forecasts generated")

    result = pd.concat(frames, ignore_index=True)

    result = normalize_keys(result)

    if len(result) != len(index):
        raise ValueError("Legacy baseline coverage mismatch")

    values = result[BASELINE_NAMES].to_numpy(
        dtype="float64"
    )

    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid legacy baseline predictions")

    return result.sort_values(KEY).reset_index(drop=True)
