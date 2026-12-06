"""Shared rolling-origin evaluation harness."""

from numbers import Integral

import numpy as np
import pandas as pd

from src.config import CFG, PROCESSED_DIR
from src.evaluation.metrics import report, segmented_report
from src.evaluation.tracking import authorize_split
from src.evaluation.tracking import log_experiment as log_experiment

SERIES = ["Store_ID", "Product_ID"]
KEY = ["Date"] + SERIES

BLOCK_DAYS = 30
HORIZONS = (7, 14, 30)

BUCKETS = ("1-7", "8-14", "15-30")


def lead_bucket(d):
    """Map a valid daily lead time to its evaluation bucket."""
    if isinstance(d, bool) or not isinstance(d, Integral):
        raise ValueError("Lead time must be an integer")

    if not 1 <= d <= BLOCK_DAYS:
        raise ValueError(f"Invalid lead time: {d}")

    if d <= 7:
        return "1-7"

    if d <= 14:
        return "8-14"

    return "15-30"


def bucket_h(d):
    """Return the direct model horizon serving a lead time."""
    return {
        "1-7": 7,
        "8-14": 14,
        "15-30": 30,
    }[lead_bucket(d)]


def make_blocks(period_start, period_end, block_days=30):
    """Partition a period into complete, non-overlapping blocks."""
    start = pd.Timestamp(period_start)
    end = pd.Timestamp(period_end)

    if pd.isna(start) or pd.isna(end):
        raise ValueError("Invalid period boundaries")

    if start != start.normalize() or end != end.normalize():
        raise ValueError("Period boundaries must be daily dates")

    if start.tz is not None or end.tz is not None:
        raise ValueError("Period boundaries must be timezone-naive")

    if end < start:
        raise ValueError("Period end precedes start")

    if (
        isinstance(block_days, bool)
        or not isinstance(block_days, Integral)
        or block_days <= 0
    ):
        raise ValueError("Invalid block length")

    days = (end - start).days + 1

    if days % block_days:
        raise ValueError("Period contains an incomplete block")

    blocks = []

    for k in range(days // block_days):
        block_start = start + pd.Timedelta(days=k * block_days)

        blocks.append({
            "block": k,
            "origin": block_start - pd.Timedelta(days=1),
            "start": block_start,
            "end": block_start + pd.Timedelta(days=block_days - 1),
        })

    return blocks


def split_blocks(split, split_cfg=None):
    """Return the configured validation or test schedule."""
    if split not in ("val", "test"):
        raise ValueError(f"Unsupported evaluation split: {split}")

    cfg = CFG["split"] if split_cfg is None else split_cfg

    return make_blocks(
        cfg[f"{split}_start"],
        cfg[f"{split}_end"],
        BLOCK_DAYS,
    )


def block_calendar(blocks):
    """Create one calendar row for every forecast date."""
    rows = []

    for b in blocks:
        dates = pd.date_range(b["start"], b["end"], freq="D")
        origin = pd.Timestamp(b["origin"])

        if len(dates) != BLOCK_DAYS:
            raise ValueError("Expected a 30-day block")

        if dates[0] != origin + pd.Timedelta(days=1):
            raise ValueError("Invalid block origin")

        for d, date in enumerate(dates, start=1):
            rows.append({
                "Date": date,
                "origin": origin,
                "block": int(b["block"]),
                "lead_time": d,
                "bucket": lead_bucket(d),
                "h_model": bucket_h(d),
            })

    if not rows:
        raise ValueError("Empty block schedule")

    calendar = pd.DataFrame(rows)

    if calendar["Date"].duplicated().any():
        raise ValueError("Overlapping evaluation blocks")

    if calendar.duplicated(["block", "lead_time"]).any():
        raise ValueError("Duplicate block identifiers")

    return calendar.sort_values("Date").reset_index(drop=True)


def normalize_keys(frame, keys=None):
    """Normalize evaluation keys without altering the input."""
    keys = KEY if keys is None else list(keys)

    missing = set(keys) - set(frame.columns)

    if missing:
        raise ValueError(f"Missing evaluation keys: {missing}")

    out = frame.copy()

    if out[keys].isna().any().any():
        raise ValueError("Null evaluation keys")

    if "Date" in keys:
        out["Date"] = pd.to_datetime(
            out["Date"], errors="raise"
        ).astype("datetime64[ns]")

        if not out["Date"].eq(out["Date"].dt.normalize()).all():
            raise ValueError("Non-daily evaluation dates")

    for col in keys:
        if col != "Date":
            out[col] = out[col].astype("string")

    if out.duplicated(keys).any():
        raise ValueError("Duplicate evaluation keys")

    return out


def add_lead_time(fc, blocks):
    """Attach and verify persistent block and lead-time metadata."""
    if "Date" not in fc.columns:
        raise ValueError("Missing forecast Date")

    out = fc.copy()

    if out.empty:
        raise ValueError("Empty forecast frame")

    out["Date"] = pd.to_datetime(
        out["Date"], errors="raise"
    ).astype("datetime64[ns]")

    if out["Date"].isna().any():
        raise ValueError("Missing forecast dates")

    calendar = block_calendar(blocks)

    metadata = [
        "origin",
        "block",
        "lead_time",
        "bucket",
        "h_model",
    ]

    supplied = [
        col for col in metadata
        if col in out.columns
    ]

    out = out.merge(
        calendar,
        on="Date",
        how="left",
        validate="many_to_one",
        suffixes=("_supplied", ""),
    )

    if out["origin"].isna().any():
        raise ValueError("Forecast date outside block schedule")

    for col in supplied:
        old = out[f"{col}_supplied"]

        if col == "origin":
            old = pd.to_datetime(old, errors="raise")

        if not old.eq(out[col]).fillna(False).all():
            raise ValueError(f"Inconsistent forecast {col}")

        out = out.drop(columns=f"{col}_supplied")

    for col in ("block", "lead_time", "h_model"):
        out[col] = out[col].astype("int64")

    return out


def validate_forecast_keys(fc, aggregated=False):
    """Reject duplicate or missing forecast identifiers."""
    keys = (
        ["Date", "unique_id", "level"]
        if aggregated
        else KEY
    )

    return normalize_keys(fc, keys)

# Day 8: rolling evaluation and scoring


def _validation_only(split):
    """Test access remains disabled until the guarded loader is added."""
    if split != "val":
        raise PermissionError("Only validation scoring is currently enabled")


def load_truth(split="val", root=None, *, allow_test=False, audit_path=None):
    """Load authorized truth and retrospective segment labels."""
    authorize_split(
        split,
        allow_test=allow_test,
        caller="load_truth",
        audit_path=audit_path,
    )

    from pathlib import Path

    root = PROCESSED_DIR if root is None else Path(root)
    start = pd.Timestamp(CFG["split"][f"{split}_start"])
    end = pd.Timestamp(CFG["split"][f"{split}_end"])

    columns = KEY + [
        "Units_Sold",
        "Units_Sold_Raw",
        "Category",
        "Promotion",
        "Festival_Window",
        "Price",
        "Row_Created",
        "Units_Imputed",
        "Negative_Fixed",
    ]

    truth = pd.read_parquet(
        root / "clean_sales.parquet",
        columns=columns,
        filters=[
            ("Date", ">=", start),
            ("Date", "<=", end),
        ],
    )

    truth = normalize_keys(truth)

    truth = truth.rename(columns={
        "Units_Sold": "y_clean",
        "Units_Sold_Raw": "y_raw",
    })

    truth["split"] = split

    classes = pd.read_parquet(
        root / "prophet/training_series_classes.parquet",
        columns=SERIES + ["demand_class", "abc_class"],
    )

    classes = normalize_keys(classes, SERIES)

    truth = truth.merge(
        classes,
        on=SERIES,
        how="left",
        validate="many_to_one",
    )

    truth["cold_start"] = truth["demand_class"].isna()

    truth["demand_class"] = (
        truth["demand_class"].fillna("cold_start")
    )

    truth["abc_class"] = (
        truth["abc_class"].fillna("unclassified")
    )

    return truth


def build_rolling_index(truth, series_index, samples, blocks):
    """Build candidate common rows from complete eligible LSTM windows."""
    truth = normalize_keys(truth)

    if not truth["split"].eq("val").all():
        raise PermissionError("Only validation index construction enabled")

    truth = add_lead_time(truth, blocks)

    flags = ["Row_Created", "Units_Imputed", "Negative_Fixed"]

    valid = truth[flags].eq(0).all(axis=1)

    for target in ("y_raw", "y_clean"):
        values = truth[target].to_numpy(dtype="float64")
        valid &= np.isfinite(values) & (values >= 0)

    truth = truth.loc[valid].copy()

    series = normalize_keys(series_index, SERIES)

    if series["series_idx"].duplicated().any():
        raise ValueError("Duplicate LSTM series identifiers")

    samples = samples.copy()
    samples["origin_date"] = pd.to_datetime(samples["origin_date"])

    origins = [b["origin"] for b in blocks]

    samples = samples.loc[
        samples["origin_date"].isin(origins)
    ].copy()

    if "split" in samples.columns:
        if not samples["split"].eq("val").all():
            raise ValueError("Unexpected LSTM sample split")

    min_history = int(CFG["split"]["min_history_for_eval"])

    samples = samples.loc[
        samples["origin_pos"].ge(min_history - 1)
    ].copy()

    eligible = samples.merge(
        series[["series_idx"] + SERIES],
        on="series_idx",
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    if not eligible["_merge"].eq("both").all():
        raise ValueError("Unknown LSTM series identifier")

    eligible = eligible.rename(
        columns={"origin_date": "origin"}
    )

    eligible = eligible[SERIES + ["origin"]]

    if eligible.duplicated().any():
        raise ValueError("Duplicate eligible LSTM windows")

    index = truth.merge(
        eligible,
        on=SERIES + ["origin"],
        how="inner",
        validate="many_to_one",
    )

    groups = SERIES + ["block"]

    counts = index.groupby(
        groups, observed=True
    )["Date"].transform("size")

    index = index.loc[counts.eq(BLOCK_DAYS)].copy()

    columns = KEY + [
        "split",
        "origin",
        "block",
        "lead_time",
        "bucket",
        "h_model",
    ]

    index = index[columns]

    if index.empty:
        raise ValueError("No complete eligible validation blocks")

    return normalize_keys(index).sort_values(
        KEY
    ).reset_index(drop=True)


def attach_truth(fc, truth, eval_index, *, allow_test=False, audit_path=None):
    """Match exactly one forecast and one truth row per required key."""
    index = normalize_keys(eval_index)
    forecast = validate_forecast_keys(fc)
    actual = normalize_keys(truth)

    split = _authorized_frame_split(
        index, allow_test, "attach_truth", audit_path
    )

    if not actual["split"].eq(split).all():
        raise ValueError("Truth split mismatch")

    if "split" in forecast.columns:
        if not forecast["split"].eq(split).all():
            raise ValueError("Forecast split mismatch")

    index = add_lead_time(index, split_blocks(split))

    if "pred" not in forecast.columns:
        raise ValueError("Missing prediction column")

    metadata = [
        "split",
        "origin",
        "block",
        "lead_time",
        "bucket",
        "h_model",
    ]

    forbidden = {
        "y_raw", "y_clean", "Units_Sold", "Units_Sold_Raw"
    }

    if forbidden.intersection(forecast.columns):
        raise ValueError("Forecast contains target columns")

    # Task 1.6 forecast integrity
    collisions = (
        set(forecast.columns)
        & set(actual.columns)
    ) - set(KEY) - set(metadata)

    if collisions:
        raise ValueError(
            f"Forecast contains truth-owned columns: {collisions}"
        )

    keep = [
        c for c in forecast.columns
        if c not in metadata
    ]

    result = index.merge(
        forecast[keep],
        on=KEY,
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    missing = int(result["_merge"].ne("both").sum())

    if missing:
        raise ValueError(f"Missing required predictions: {missing}")

    result = result.drop(columns="_merge")

    if "forecast_origin" in result.columns:
        result["forecast_origin"] = pd.to_datetime(
            result["forecast_origin"], errors="raise"
        )

        if not result["forecast_origin"].le(
            result["origin"]
        ).all():
            raise ValueError(
                "Forecast information cutoff exceeds block origin"
            )

    for col in metadata:
        if col in forecast.columns:
            supplied = forecast[KEY + [col]].rename(
                columns={col: "_supplied"}
            )

            check = result[KEY + [col]].merge(
                supplied,
                on=KEY,
                validate="one_to_one",
            )

            old = check["_supplied"]

            if col == "origin":
                old = pd.to_datetime(old)

            if not old.eq(check[col]).fillna(False).all():
                raise ValueError(f"Inconsistent forecast {col}")

    truth_columns = KEY + [
        c for c in actual.columns
        if c not in result.columns and c not in KEY
    ]

    result = result.merge(
        actual[truth_columns],
        on=KEY,
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not result["_merge"].eq("both").all():
        raise ValueError("Missing required truth rows")

    result = result.drop(columns="_merge")

    for col in ("pred", "y_raw", "y_clean"):
        values = result[col].to_numpy(dtype="float64")

        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid values in {col}")

    if ("pred_lo" in result) != ("pred_hi" in result):
        raise ValueError("Both interval bounds must be supplied")

    if "pred_lo" in result:
        bounds = result[["pred_lo", "pred_hi"]].to_numpy(
            dtype="float64"
        )

        if not np.isfinite(bounds).all():
            raise ValueError("Non-finite prediction intervals")

        if not (
            result["pred_lo"].ge(0)
            & result["pred_lo"].le(result["pred"])
            & result["pred_hi"].ge(result["pred"])
        ).all():
            raise ValueError("Invalid prediction intervals")

    return result.sort_values(KEY).reset_index(drop=True)


def score(frame, target="y_raw", by=None, *, allow_test=False, audit_path=None):
    """Score attached forecasts using the Week 1 metric convention."""
    if target not in ("y_raw", "y_clean"):
        raise ValueError("Unsupported scoring target")

    _authorized_frame_split(
        frame, allow_test, "score", audit_path
    )

    if by is None:
        return report(frame, y=target, p="pred")

    return segmented_report(
        frame,
        by=by,
        y=target,
        p="pred",
    )


def score_segments(frame, target="y_raw", *, allow_test=False, audit_path=None):
    """Return standard diagnostic segment reports."""
    dimensions = [
        "lead_time",
        "bucket",
        "block",
        "demand_class",
        "abc_class",
        "Category",
        "Store_ID",
        "Promotion",
        "Festival_Window",
        "cold_start",
    ]

    results = {}

    for dim in dimensions:
        if dim in frame.columns:
            results[dim] = score(
                frame, target, by=dim,
                allow_test=allow_test,
                audit_path=audit_path,
            )

    return results


def totals_30d(frame, *, allow_test=False, audit_path=None):
    """Return complete series-block totals only."""
    frame = validate_forecast_keys(frame)

    split = _authorized_frame_split(
        frame, allow_test, "totals_30d", audit_path
    )

    frame = add_lead_time(frame, split_blocks(split))

    groups = SERIES + ["split", "origin", "block"]

    totals = frame.groupby(
        groups, observed=True, dropna=False
    ).agg(
        y_raw=("y_raw", "sum"),
        y_clean=("y_clean", "sum"),
        pred=("pred", "sum"),
        n_days=("Date", "nunique"),
    ).reset_index()

    return totals.loc[
        totals["n_days"].eq(BLOCK_DAYS)
    ].reset_index(drop=True)


def aggregate_forecasts(frame, level, *, allow_test=False, audit_path=None):
    """Aggregate predictions and truth over identical evaluated rows."""
    frame = validate_forecast_keys(frame)

    split = _authorized_frame_split(
        frame, allow_test, "aggregate_forecasts", audit_path
    )

    frame = add_lead_time(frame, split_blocks(split))

    dimensions = {
        "total": [],
        "category": ["Category"],
        "store": ["Store_ID"],
        "store_category": ["Store_ID", "Category"],
    }

    if level not in dimensions:
        raise ValueError(f"Unsupported hierarchy level: {level}")

    groups = [
        "Date",
        "split",
        "origin",
        "block",
        "lead_time",
        "bucket",
    ] + dimensions[level]

    result = frame.groupby(
        groups, observed=True, dropna=False
    ).agg(
        y_raw=("y_raw", "sum"),
        y_clean=("y_clean", "sum"),
        pred=("pred", "sum"),
        n_series=("Product_ID", "size"),
    ).reset_index()

    result["level"] = level
    result["population"] = "matched_evaluation_rows"

    return result


def skill_score(model_error, baseline_error):
    """Relative error reduction against a positive baseline error."""
    if not np.isfinite(model_error) or model_error < 0:
        raise ValueError("Invalid model error")

    if not np.isfinite(baseline_error) or baseline_error <= 0:
        return np.nan

    return float(1 - model_error / baseline_error)


def _authorized_frame_split(
    frame, allow_test, caller, audit_path
):
    splits = frame["split"].drop_duplicates().tolist()

    if len(splits) != 1:
        raise ValueError("Expected exactly one evaluation split")

    split = splits[0]

    authorize_split(
        split,
        allow_test=allow_test,
        caller=caller,
        audit_path=audit_path,
    )

    return split
