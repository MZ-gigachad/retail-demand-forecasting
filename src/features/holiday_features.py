"""Known-future holiday and festival features."""

import numpy as np
import pandas as pd

from src.config import EXTERNAL_DIR, DATE_COL
from src.data.calendar_india import build_holiday_calendar
from src.features.registry import register


FESTIVAL_ALIASES = {
    "id-ul-fitr": "Eid",
    "eid al-fitr": "Eid",
    "id-ul-zuha (bakrid)": "Bakrid",
    "eid al-adha": "Bakrid",
    "id-ul-zuha": "Bakrid",
    "bakrid": "Bakrid",
    "eid": "Eid",
}

MAJOR_FESTIVALS = {
    "Diwali",
    "Holi",
    "Dussehra",
    "Eid",
    "Christmas",
    "Pongal",
    "Onam",
    "Ganesh Chaturthi",
    "Bakrid",
    "Republic Day",
    "Independence Day",
}


def normalize_name(name):
    """Normalize festival aliases without changing source data."""

    if pd.isna(name):
        return "None"

    name = str(name).strip()

    return FESTIVAL_ALIASES.get(
        name.casefold(), name
    )


def extended_calendar(data_end, future_days=90, cap=60):
    """Extend the saved calendar while preserving historical values."""

    original = pd.read_parquet(
        EXTERNAL_DIR / "holidays_india.parquet"
    )

    original[DATE_COL] = pd.to_datetime(
        original[DATE_COL]
    )

    start = original[DATE_COL].min()
    end = original[DATE_COL].max()

    padding = max(cap, 7)

    extended_start = start - pd.Timedelta(
        days=padding
    )

    extended_end = max(
        end, pd.Timestamp(data_end)
    ) + pd.Timedelta(
        days=future_days + padding
    )

    generated = build_holiday_calendar(
        extended_start,
        extended_end,
    )

    outside = generated.loc[
        ~generated[DATE_COL].between(start, end)
    ]

    calendar = pd.concat(
        [original, outside],
        ignore_index=True,
    ).sort_values(
        DATE_COL
    ).reset_index(drop=True)

    if calendar[DATE_COL].duplicated().any():
        raise ValueError("Duplicate calendar dates")

    if not calendar[DATE_COL].diff().dropna().eq(
        pd.Timedelta(days=1)
    ).all():
        raise ValueError("Missing calendar dates")

    return calendar


def days_to_next(dates, event_dates, cap):
    """Days until next event, including the current date."""

    d = np.asarray(dates, dtype="datetime64[D]")

    ev = np.unique(
        np.asarray(event_dates, dtype="datetime64[D]")
    )

    idx = np.searchsorted(ev, d, side="left")

    out = np.full(len(d), cap, dtype="int16")

    ok = idx < len(ev)

    out[ok] = np.minimum(
        (ev[idx[ok]] - d[ok]).astype(int),
        cap,
    )

    return out


def days_since_last(dates, event_dates, cap):
    """Days since previous event, including the current date."""

    d = np.asarray(dates, dtype="datetime64[D]")

    ev = np.unique(
        np.asarray(event_dates, dtype="datetime64[D]")
    )

    idx = np.searchsorted(ev, d, side="right") - 1

    out = np.full(len(d), cap, dtype="int16")

    ok = idx >= 0

    out[ok] = np.minimum(
        (d[ok] - ev[idx[ok]]).astype(int),
        cap,
    )

    return out


def add_holiday_features(df, cfg, calendar=None):
    """Add calendar-based features without using sales targets."""

    cap = int(cfg["holiday_distance_cap"])

    if not 1 <= cap <= 32767:
        raise ValueError("Invalid holiday distance cap")

    if calendar is None:
        calendar = extended_calendar(
            df[DATE_COL].max(),
            cfg["calendar_future_days"],
            cap,
        )

    cal = calendar.copy().sort_values(
        DATE_COL
    ).reset_index(drop=True)

    cal[DATE_COL] = pd.to_datetime(cal[DATE_COL])

    if cal[DATE_COL].duplicated().any():
        raise ValueError("Duplicate calendar dates")

    if not cal[DATE_COL].diff().dropna().eq(
        pd.Timedelta(days=1)
    ).all():
        raise ValueError("Calendar contains gaps")

    padding = pd.Timedelta(days=max(cap, 7))

    if (
        cal[DATE_COL].min() > df[DATE_COL].min() - padding
        or cal[DATE_COL].max() < df[DATE_COL].max() + padding
    ):
        raise ValueError("Insufficient calendar padding")

    names = cal["Holiday_Name"].map(normalize_name)

    cal["holiday"] = cal["Holiday"].astype("int8")

    cal["festival_window"] = (
        cal["Festival_Window"].astype("int8")
    )

    special = set(cfg["special_days"])

    cal["special_day"] = np.where(
        cal["holiday"].eq(0),
        "None",
        np.where(
            names.isin(special),
            names,
            "Other_Holiday",
        ),
    )

    cal["festival_name_grp"] = (
        cal["Festival_Name"].map(normalize_name)
    )

    holiday_dates = cal.loc[
        cal["holiday"].eq(1), DATE_COL
    ]

    festival_dates = cal.loc[
        cal["holiday"].eq(1)
        & names.isin(MAJOR_FESTIVALS),
        DATE_COL,
    ]

    cal["days_to_next_holiday"] = days_to_next(
        cal[DATE_COL], holiday_dates, cap
    )

    cal["days_since_last_holiday"] = days_since_last(
        cal[DATE_COL], holiday_dates, cap
    )

    cal["days_to_next_festival"] = days_to_next(
        cal[DATE_COL], festival_dates, cap
    )

    cal["days_since_last_festival"] = days_since_last(
        cal[DATE_COL], festival_dates, cap
    )

    # Exclude today from previous and next seven-day counts.

    h = cal["holiday"]

    cal["holiday_in_prev_7"] = (
        h.shift(1)
        .rolling(7, min_periods=7)
        .sum()
    )

    cal["holiday_in_next_7"] = (
        h.iloc[::-1]
        .shift(1)
        .rolling(7, min_periods=7)
        .sum()
        .iloc[::-1]
    )

    cal["is_christmas_day"] = (
        cal[DATE_COL].dt.month.eq(12)
        & cal[DATE_COL].dt.day.eq(25)
    ).astype("int8")

    descriptions = {
        "holiday": "Public holiday or festival indicator.",
        "festival_window": "Original pre-festival window flag.",
        "special_day": "Grouped special holiday name.",
        "festival_name_grp": "Normalized festival window name.",
        "days_to_next_holiday": "Capped days to next holiday.",
        "days_since_last_holiday": "Capped days since holiday.",
        "days_to_next_festival": "Capped days to next major festival.",
        "days_since_last_festival": "Capped days since major festival.",
        "holiday_in_next_7": "Holiday count in next seven days.",
        "holiday_in_prev_7": "Holiday count in previous seven days.",
        "is_christmas_day": "December 25 indicator.",
    }

    feature_cols = list(descriptions)

    data = df.merge(
        cal[[DATE_COL] + feature_cols],
        on=DATE_COL,
        how="left",
        sort=False,
        validate="many_to_one",
    )

    if len(data) != len(df):
        raise ValueError("Calendar merge changed row count")

    if data[feature_cols].isna().any().any():
        raise ValueError("Missing holiday feature values")

    for col in ["special_day", "festival_name_grp"]:
        data[col] = data[col].astype("category")

    for col in ["holiday_in_next_7", "holiday_in_prev_7"]:
        data[col] = data[col].astype("int8")

    for name, description in descriptions.items():

        models = ("prophet", "lstm", "catboost")

        if name in {"special_day", "festival_name_grp"}:
            models = ("lstm", "catboost")

        register(
            name=name,
            group="holiday",
            availability="K",
            horizon_shifted=False,
            warmup_days=0,
            models=models,
            description=description,
        )

    return data
