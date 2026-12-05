
"""Shared training and evaluation row eligibility rules."""

import pandas as pd

from src.datasets.split import assign_split

KEYS = ["Date", "Store_ID", "Product_ID"]

ERROR_FLAGS = [
    "Row_Created",
    "Units_Imputed",
    "Negative_Fixed",
]

REQUIRED_HISTORY = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_21",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_28",
    "rolling_std_7",
    "rolling_std_28",
]


def train_mask(frame, split_cfg, horizon):

    if horizon not in (7, 14, 30):
        raise ValueError("Unsupported forecasting horizon")

    split = assign_split(frame["Date"], split_cfg)

    min_age = 28 + horizon - 1

    return (
        split.eq("train")
        & frame["series_age_days"].ge(min_age)
        & frame["Units_Sold"].notna()
        & frame["Units_Sold"].ge(0)
    )


def evaluation_policy(frame, split_cfg, max_horizon=30):
    """Return eligibility mask and mutually exclusive drop reasons."""

    required = (
        KEYS
        + ERROR_FLAGS
        + REQUIRED_HISTORY
        + ["series_age_days", "Units_Sold_Raw"]
    )

    missing = set(required) - set(frame.columns)

    if missing:
        raise ValueError(f"Missing evaluation columns: {missing}")

    if frame[KEYS].isna().any().any():
        raise ValueError("Missing evaluation keys")

    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicate evaluation keys")

    dates = pd.to_datetime(frame["Date"])

    split = assign_split(dates, split_cfg)

    reason = pd.Series(
        "eligible",
        index=frame.index,
        dtype="object",
    )

    def reject(condition, label):

        mask = reason.eq("eligible") & condition

        reason.loc[mask] = label

    reject(
        dates.gt(pd.Timestamp(split_cfg["test_end"])),
        "lookahead_trim",
    )

    reject(
        ~split.isin(["val", "test"]),
        "outside_eval_split",
    )

    reject(
        frame["series_age_days"].isna()
        | frame["series_age_days"].lt(
            split_cfg["min_history_for_eval"]
        ),
        "insufficient_history",
    )

    reject(
        ~frame[ERROR_FLAGS].eq(0).all(axis=1),
        "repaired_target",
    )

    reject(
        frame["Units_Sold_Raw"].isna()
        | frame["Units_Sold_Raw"].lt(0),
        "invalid_raw_target",
    )

    reject(
        frame[REQUIRED_HISTORY].isna().any(axis=1),
        "missing_history_features",
    )

    origin = dates - pd.Timedelta(days=max_horizon)

    reject(
        origin.lt(pd.Timestamp(split_cfg["train_end"])),
        "origin_before_fit_cutoff",
    )

    return reason.eq("eligible"), reason


def common_eval_mask(frame, split_cfg):

    mask, _ = evaluation_policy(frame, split_cfg)

    return mask


def build_eval_index(frame, split_cfg):

    mask, reason = evaluation_policy(
        frame,
        split_cfg,
    )

    split = assign_split(
        frame["Date"],
        split_cfg,
    )

    index = frame.loc[mask, KEYS].copy()

    index["split"] = split.loc[mask].to_numpy()

    index = index.sort_values(
        KEYS
    ).reset_index(drop=True)

    ledger = pd.crosstab(
        split.rename("split"),
        reason.rename("reason"),
    )

    assert int(ledger.to_numpy().sum()) == len(frame)

    assert len(index) == int(mask.sum())

    assert not index.duplicated(KEYS).any()

    return index, ledger
