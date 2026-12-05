"""Integrated horizon-aware feature engineering pipeline."""

import gc
import time
from numbers import Integral

import numpy as np
import pandas as pd

from src.config import CFG, DATE_COL, EXTERNAL_DIR, TARGET_COL
from src.features.base import check_no_forbidden, prepare
from src.features.business_features import (
    add_inventory_features,
    add_price_promo_features,
    add_static_features,
    fit_price_reference,
)
from src.features.external_features import (
    add_weather_features,
    fit_climatology,
)
from src.features.holiday_features import (
    add_holiday_features,
    extended_calendar,
)
from src.features.lag_features import add_lag_features
from src.features.model_features import get_feature_sets
from src.features.registry import REGISTRY, clear_registry
from src.features.rolling_features import add_rolling_features
from src.features.time_features import add_time_features

EXPECTED_FEATURE_COUNTS = {
    "time": 20,
    "holiday": 11,
    "lag": 7,
    "rolling": 13,
    "business": 11,
    "inventory": 4,
    "static": 9,
    "external": 4,
}

EXPECTED_FEATURE_COUNT = sum(
    EXPECTED_FEATURE_COUNTS.values()
)


def _validate_horizon(horizon):

    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, Integral)
        or horizon < 1
    ):
        raise ValueError(
            "Horizon must be a positive integer."
        )

    return int(horizon)


def _memory_mb(df):

    return (
        df.memory_usage(deep=True).sum()
        / 1024**2
    )


def _audit_features(df, original_columns):

    names = list(REGISTRY)

    check_no_forbidden(names)

    if len(names) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_COUNT} features, "
            f"found {len(names)}."
        )

    missing = set(names) - set(df.columns)

    if missing:
        raise ValueError(
            f"Registered features missing from frame: {missing}"
        )

    new_columns = set(df.columns) - original_columns

    unregistered = new_columns - set(names)

    if unregistered:
        raise ValueError(
            f"Unregistered feature columns: {unregistered}"
        )

    for name, spec in REGISTRY.items():

        if spec.availability == "H":
            if not spec.horizon_shifted:
                raise ValueError(
                    f"Unshifted historical feature: {name}"
                )

        col = df[name]

        if pd.api.types.is_numeric_dtype(col):

            if np.isinf(
                col.to_numpy(
                    dtype=np.float64,
                    na_value=np.nan,
                )
            ).any():
                raise ValueError(
                    f"Infinite values in feature: {name}"
                )

        if spec.availability in {"K", "S"}:

            if col.isna().any():
                raise ValueError(
                    f"Missing known/static feature: {name}"
                )

    feature_sets = get_feature_sets(
        allow_planned=False
    )

    for set_name, features in feature_sets.items():

        check_no_forbidden(features)

        if not set(features).issubset(df.columns):
            raise ValueError(
                f"Invalid model feature set: {set_name}"
            )

        if any(
            REGISTRY[f].availability == "P"
            for f in features
        ):
            raise ValueError(
                f"Unexpected planned feature: {set_name}"
            )

    return feature_sets


def build_feature_frame(
    df,
    horizon=None,
    fit_end=None,
    cfg=None,
    *,
    forecast_origin=None,
    product_master=None,
    store_master=None,
    price_reference=None,
    climatology=None,
    global_start=None,
    launch_dates=None,
    verbose=True,
):
    """Build a horizon-aware feature frame.

    Historical features for target date t use observations
    no later than t minus horizon.

    Learned references are fitted using fit_end only.
    Supplied fitted references are reused without refitting.
    Optional time anchors preserve consistent time features.

    For future inference, supply forecast_origin and mask
    unobserved historical inputs after that origin.

    Planned price/promotion columns remain conditional
    inputs and are excluded from default model feature sets.
    """

    started = time.perf_counter()

    cfg = CFG["features"] if cfg is None else cfg

    if horizon is None:
        horizon = cfg["horizon"]

    horizon = _validate_horizon(horizon)

    offset = horizon - 1

    if fit_end is None:
        raise ValueError(
            "Explicit training fit_end is required."
        )

    fit_end = pd.Timestamp(fit_end)

    if pd.isna(fit_end):
        raise ValueError("Invalid training cutoff.")

    clear_registry()

    def log(message):
        if verbose:
            print(message, flush=True)

    log(
        f"Building features: horizon={horizon}, "
        f"offset={offset}, fit_end={fit_end.date()}"
    )

    try:

        data = prepare(df)

        original_columns = set(data.columns)

        overlap = {
            c for c in data.columns
            if c in {
                "lag_1",
                "rolling_mean_7",
                "store_id",
                "temp_normal",
            }
        }

        if overlap:
            raise ValueError(
                f"Expected raw clean frame, found features: {overlap}"
            )

        dates = data[DATE_COL]

        if fit_end < dates.min():
            raise ValueError(
                "Training cutoff precedes available history."
            )

        if fit_end > dates.max():
            raise ValueError(
                "Training cutoff exceeds available dates."
            )

        if forecast_origin is not None:

            origin = pd.Timestamp(forecast_origin)

            if pd.isna(origin):
                raise ValueError(
                    "Invalid forecast origin."
                )

            if fit_end > origin:
                raise ValueError(
                    "Training cutoff exceeds forecast origin."
                )

            future = dates > origin

            if not future.any():
                raise ValueError(
                    "No future rows after forecast origin."
                )

            if dates.loc[future].max() > (
                origin + pd.Timedelta(days=horizon)
            ):
                raise ValueError(
                    "Future dates exceed selected horizon."
                )

            historical_inputs = [
                TARGET_COL,
                "Inventory",
                "Stockout_Flag",
                "Temperature",
                "Rainfall_mm",
            ]

            for col in historical_inputs:

                if col not in data.columns:
                    raise ValueError(
                        f"Missing historical input: {col}"
                    )

                if data.loc[future, col].notna().any():
                    raise ValueError(
                        f"Unobserved future values in {col}"
                    )

        if product_master is None:

            product_master = pd.read_parquet(
                EXTERNAL_DIR / "product_master.parquet"
            )

        if store_master is None:

            store_master = pd.read_parquet(
                EXTERNAL_DIR / "store_master.parquet"
            )

        if price_reference is None:

            price_reference = fit_price_reference(
                data,
                product_master,
                cfg,
                fit_end=fit_end,
            )

        if climatology is None:

            climatology = fit_climatology(
                data,
                fit_end=fit_end,
            )

        for name, table in [
            ("price_reference", price_reference),
            ("climatology", climatology),
        ]:

            if not isinstance(table, pd.DataFrame):
                raise ValueError(f"Invalid fitted table: {name}")

            if table.empty or "fit_end" not in table.columns:
                raise ValueError(f"Missing fitted state: {name}")

            cutoffs = pd.to_datetime(table["fit_end"])

            if cutoffs.isna().any() or not cutoffs.eq(fit_end).all():
                raise ValueError(f"Fit cutoff mismatch: {name}")

        calendar = extended_calendar(
            data[DATE_COL].max(),
            future_days=cfg["calendar_future_days"],
            cap=cfg["holiday_distance_cap"],
        )

        expected_rows = len(data)

        log(
            f"Prepared {expected_rows:,} rows | "
            f"{_memory_mb(data):.2f} MB"
        )

        stages = [
            (
                "Time",
                lambda x: add_time_features(
                    x,
                    cfg,
                    global_start=global_start,
                    launch_dates=launch_dates,
                ),
            ),
            (
                "Holiday",
                lambda x: add_holiday_features(
                    x, cfg, calendar=calendar
                ),
            ),
            (
                "Lag",
                lambda x: add_lag_features(
                    x, cfg, offset=offset
                ),
            ),
            (
                "Rolling",
                lambda x: add_rolling_features(
                    x, cfg, offset=offset
                ),
            ),
            (
                "Price and promotion",
                lambda x: add_price_promo_features(
                    x, cfg, offset=offset
                ),
            ),
            (
                "Inventory",
                lambda x: add_inventory_features(
                    x, cfg, offset=offset
                ),
            ),
            (
                "Static",
                lambda x: add_static_features(
                    x,
                    product_master,
                    store_master,
                    price_reference,
                ),
            ),
            (
                "Weather",
                lambda x: add_weather_features(
                    x,
                    cfg,
                    climatology,
                    offset=offset,
                ),
            ),
        ]

        for stage_name, function in stages:

            stage_start = time.perf_counter()

            before = len(REGISTRY)

            data = function(data)

            if len(data) != expected_rows:
                raise ValueError(
                    f"Row count changed during {stage_name}"
                )

            added = len(REGISTRY) - before

            log(
                f"PASS: {stage_name} | "
                f"+{added} features | "
                f"{time.perf_counter()-stage_start:.2f}s"
            )

            gc.collect()

        feature_sets = _audit_features(
            data,
            original_columns,
        )

        data.attrs["horizon"] = horizon

        data.attrs["fit_end"] = (
            fit_end.isoformat()
        )

        data.attrs["forecast_origin"] = (
            None
            if forecast_origin is None
            else pd.Timestamp(
                forecast_origin
            ).isoformat()
        )

        data.attrs["feature_names"] = list(REGISTRY)

        data.attrs["model_feature_sets"] = feature_sets

        data.attrs["planned_features_verified"] = False

        log(
            f"PASS: Registry audit - "
            f"{len(REGISTRY)} features"
        )

        for name, features in feature_sets.items():

            log(
                f"{name}: {len(features)} features"
            )

        log(
            f"Final shape: {data.shape} | "
            f"Memory: {_memory_mb(data):.2f} MB"
        )

        log(
            f"Build completed in "
            f"{time.perf_counter()-started:.2f}s"
        )

        return data

    except BaseException:

        clear_registry()

        raise


def make_future_frame(df, horizon_days, plan=None):
    """Append future rows without unobserved historical inputs.

    An optional plan must contain Date, Store_ID, Product_ID,
    Price, Regular_Price, Discount_Pct and Promotion.

    Without a plan, assume the last observed regular price
    and no future promotions.
    """

    horizon_days = _validate_horizon(horizon_days)

    history = prepare(df)

    keys = ["Store_ID", "Product_ID"]
    row_keys = keys + [DATE_COL]

    origin = history[DATE_COL].max()

    if history[TARGET_COL].isna().any():
        raise ValueError(
            "Expected observed historical target values."
        )

    last = (
        history.groupby(keys, observed=True)
        .tail(1)
        .reset_index(drop=True)
    )

    if not last[DATE_COL].eq(origin).all():
        raise ValueError(
            "All forecast series must reach the forecast origin."
        )

    future_dates = pd.date_range(
        origin + pd.Timedelta(days=1),
        periods=horizon_days,
        freq="D",
    )

    future = last.loc[
        last.index.repeat(horizon_days)
    ].reset_index(drop=True)

    future[DATE_COL] = np.tile(
        future_dates.to_numpy(),
        len(last),
    )

    static_columns = {
        "Store_ID",
        "Product_ID",
        "Category",
        "Department",
        "City",
        "Store_Type",
        "Size_Sqft",
        DATE_COL,
    }

    # Do not carry historical observations or cleaning
    # metadata into future rows.
    for col in future.columns:
        if col not in static_columns:
            future[col] = np.nan

    plan_columns = [
        "Price",
        "Regular_Price",
        "Discount_Pct",
        "Promotion",
    ]

    if plan is None:

        regular = last["Regular_Price"].to_numpy(
            dtype=np.float64
        )

        if (
            not np.isfinite(regular).all()
            or (regular <= 0).any()
        ):
            raise ValueError(
                "Invalid regular-price fallback."
            )

        future["Regular_Price"] = np.repeat(
            regular, horizon_days
        )

        future["Price"] = future["Regular_Price"]

        future["Discount_Pct"] = 0.0
        future["Promotion"] = 0

        plan_source = "regular_price_no_promotion_assumption"

    else:

        plan = plan.copy()

        required = row_keys + plan_columns

        missing = set(required) - set(plan.columns)

        if missing:
            raise ValueError(
                f"Missing plan columns: {missing}"
            )

        plan[DATE_COL] = pd.to_datetime(
            plan[DATE_COL], errors="raise"
        )

        if plan[row_keys].isna().any().any():
            raise ValueError("Missing plan keys.")

        if plan.duplicated(row_keys).any():
            raise ValueError("Duplicate plan keys.")

        future = future.drop(
            columns=plan_columns
        ).merge(
            plan[required],
            on=row_keys,
            how="left",
            validate="one_to_one",
            sort=False,
        )

        if future[plan_columns].isna().any().any():
            raise ValueError(
                "Plan does not cover every future row."
            )

        plan_source = "caller_supplied_plan_unverified"

    for col in plan_columns:

        future[col] = pd.to_numeric(
            future[col], errors="raise"
        )

        if not np.isfinite(future[col]).all():
            raise ValueError(
                f"Invalid future plan values: {col}"
            )

    if not future["Price"].gt(0).all():
        raise ValueError("Future prices must be positive.")

    if not future["Regular_Price"].gt(0).all():
        raise ValueError("Invalid future regular prices.")

    if not future["Discount_Pct"].between(0, 1).all():
        raise ValueError("Invalid future discounts.")

    if not future["Promotion"].isin([0, 1]).all():
        raise ValueError("Invalid future promotion flags.")

    expected_discount = (
        1 - future["Price"] / future["Regular_Price"]
    ).clip(lower=0)

    if not np.allclose(
        future["Discount_Pct"],
        expected_discount,
        atol=0.0002,
        rtol=0,
    ):
        raise ValueError(
            "Future discounts disagree with planned prices."
        )

    for col in [
        "Price",
        "Regular_Price",
        "Discount_Pct",
    ]:
        future[col] = future[col].astype("float32")

    future["Promotion"] = future["Promotion"].astype("int8")

    # Preserve categorical dtypes before concatenation.
    for col in history.columns:

        if isinstance(
            history[col].dtype,
            pd.CategoricalDtype,
        ):
            future[col] = pd.Categorical(
                future[col],
                categories=history[col].cat.categories,
                ordered=history[col].cat.ordered,
            )

    # Explicitly align all-missing future columns
    # to avoid version-dependent concat inference.
    for col in history.columns:

        if not future[col].isna().all():
            continue

        dtype = history[col].dtype

        if isinstance(dtype, pd.CategoricalDtype):
            continue

        if (
            pd.api.types.is_integer_dtype(dtype)
            and not pd.api.types.is_extension_array_dtype(dtype)
        ):
            history[col] = history[col].astype("float64")
            future[col] = future[col].astype("float64")

        elif (
            pd.api.types.is_bool_dtype(dtype)
            and not pd.api.types.is_extension_array_dtype(dtype)
        ):
            history[col] = history[col].astype("boolean")
            future[col] = future[col].astype("boolean")

        else:
            future[col] = pd.Series(
                index=future.index,
                dtype=dtype,
            )

    extended = pd.concat(
        [history, future],
        ignore_index=True,
    )

    extended = prepare(extended)

    mask = extended[DATE_COL] > origin

    expected_future_rows = len(last) * horizon_days

    if int(mask.sum()) != expected_future_rows:
        raise ValueError("Unexpected future row count.")

    for col in [
        TARGET_COL,
        "Inventory",
        "Stockout_Flag",
        "Temperature",
        "Rainfall_mm",
    ]:

        if extended.loc[mask, col].notna().any():
            raise ValueError(
                f"Future historical input populated: {col}"
            )

    extended.attrs["forecast_origin"] = origin.isoformat()
    extended.attrs["future_days"] = horizon_days
    extended.attrs["plan_source"] = plan_source
    extended.attrs["planned_features_verified"] = False

    return extended


def main():
    """Generate a historical feature dataset from the CLI."""

    import argparse
    import os

    from src.config import PROCESSED_DIR

    parser = argparse.ArgumentParser(
        description="Build horizon-aware retail features."
    )

    parser.add_argument(
        "--horizon",
        type=int,
        default=CFG["features"]["horizon"],
    )

    parser.add_argument(
        "--fit-end",
        required=True,
        help="Explicit training cutoff in YYYY-MM-DD format.",
    )

    args = parser.parse_args()

    horizon = _validate_horizon(args.horizon)

    source = PROCESSED_DIR / "clean_sales.parquet"

    output = (
        PROCESSED_DIR / f"features_h{horizon}.parquet"
    )

    temporary = (
        PROCESSED_DIR / f"features_h{horizon}.tmp.parquet"
    )

    print(f"Loading {source}", flush=True)

    raw = pd.read_parquet(source)

    result = build_feature_frame(
        raw,
        horizon=horizon,
        fit_end=args.fit_end,
    )

    del raw
    gc.collect()

    try:

        result.to_parquet(
            temporary,
            index=False,
            compression="snappy",
        )

        import pyarrow.parquet as pq

        metadata = pq.ParquetFile(temporary).metadata

        if metadata.num_rows != len(result):
            raise ValueError(
                "Saved Parquet row count mismatch."
            )

        if metadata.num_columns != len(result.columns):
            raise ValueError(
                "Saved Parquet column count mismatch."
            )

        os.replace(temporary, output)

    finally:

        if temporary.exists():
            temporary.unlink()

    print(
        f"PASS: Saved {output}",
        flush=True,
    )

    print(
        f"Rows: {len(result):,}",
        flush=True,
    )

    print(
        f"Registered features: {len(REGISTRY)}",
        flush=True,
    )

    print(
        f"File size: {output.stat().st_size / 1024**2:.2f} MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
