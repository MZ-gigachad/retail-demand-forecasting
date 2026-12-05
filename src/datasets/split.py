
"""Chronological holdout and expanding-window CV utilities."""

import pandas as pd


def propose_split(
    data_end,
    cal=None,
    val_days=120,
    test_days=240,
    lookahead_trim=7,
):
    if val_days < 1 or test_days < 1 or lookahead_trim < 0:
        raise ValueError("Invalid split window lengths")

    data_end = pd.Timestamp(data_end)

    test_end = data_end - pd.Timedelta(days=lookahead_trim)
    test_start = test_end - pd.Timedelta(days=test_days - 1)

    val_end = test_start - pd.Timedelta(days=1)
    val_start = val_end - pd.Timedelta(days=val_days - 1)

    train_end = val_start - pd.Timedelta(days=1)

    return {
        "train_end": train_end,
        "val_start": val_start,
        "val_end": val_end,
        "test_start": test_start,
        "test_end": test_end,
    }


def festivals_in(cal, start, end):
    dates = pd.to_datetime(cal["Date"])

    mask = (
        dates.between(pd.Timestamp(start), pd.Timestamp(end))
        & cal["Holiday"].eq(1)
    )

    return cal.loc[
        mask, ["Date", "Holiday_Name"]
    ].sort_values("Date")


def validate_split(s):
    keys = [
        "train_end",
        "val_start",
        "val_end",
        "test_start",
        "test_end",
    ]

    dates = {k: pd.Timestamp(s[k]) for k in keys}

    if any(pd.isna(v) for v in dates.values()):
        raise ValueError("Split dates cannot be missing")

    day = pd.Timedelta(days=1)

    if not (
        dates["val_start"] == dates["train_end"] + day
        and dates["val_start"] <= dates["val_end"]
        and dates["test_start"] == dates["val_end"] + day
        and dates["test_start"] <= dates["test_end"]
    ):
        raise ValueError("Invalid chronological split")

    return dates


def assign_split(dates, s):
    s = validate_split(s)
    dates = pd.to_datetime(dates)

    if dates.isna().any():
        raise ValueError("Missing target dates")

    result = pd.Series(
        "train", index=dates.index, dtype="object"
    )

    result.loc[dates > s["train_end"]] = "val"
    result.loc[dates > s["val_end"]] = "test"
    result.loc[dates > s["test_end"]] = "excluded"

    return result


def make_cv_folds(train_end, n_folds=3, fold_days=60):
    if n_folds < 1 or fold_days < 1:
        raise ValueError("Invalid CV configuration")

    train_end = pd.Timestamp(train_end)

    if pd.isna(train_end):
        raise ValueError("Missing training cutoff")

    folds = []

    for i in range(n_folds, 0, -1):
        val_end = train_end - pd.Timedelta(
            days=(i - 1) * fold_days
        )

        val_start = val_end - pd.Timedelta(
            days=fold_days - 1
        )

        folds.append({
            "fold": n_folds - i + 1,
            "train_end": val_start - pd.Timedelta(days=1),
            "val_start": val_start,
            "val_end": val_end,
        })

    return folds


def origin_eligible(dates, horizon, fit_end):
    """Check that forecast origins do not precede fitting."""

    if horizon < 1:
        raise ValueError("Horizon must be positive")

    dates = pd.to_datetime(dates)

    origins = dates - pd.Timedelta(days=horizon)

    return origins >= pd.Timestamp(fit_end)
