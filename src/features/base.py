"""Base preparation and feature safety checks."""

import pandas as pd

from src.config import (
    DATE_COL,
    STORE_COL,
    PRODUCT_COL,
    TARGET_COL,
)


SERIES = [STORE_COL, PRODUCT_COL]
KEY = [DATE_COL, STORE_COL, PRODUCT_COL]

REQUIRED_COLUMNS = KEY + [TARGET_COL]

CATEGORICAL_COLUMNS = [
    STORE_COL,
    PRODUCT_COL,
    "Category",
    "Department",
    "City",
]

FORBIDDEN_COLUMNS = {
    TARGET_COL,
    "Revenue",
    "Units_Sold_Raw",
    "Units_Sold_Original",
    "Inventory",
    "Stockout_Flag",
    "Shortfall",
    "Temperature",
    "Rainfall_mm",
    "Possible_Censored",
    "Outlier_Capped",
    "Units_Imputed",
    "Negative_Fixed",
    "Row_Created",
    "Price_Imputed",
    "Promotion_Recomputed",
    "Inventory_Imputed",
    "Temp_Imputed",
    "Dormant_Flag",
}


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Validate, sort and reduce memory without creating features."""

    missing = set(REQUIRED_COLUMNS) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if df.empty:
        raise ValueError("Input dataframe is empty")

    data = df.copy()

    data[DATE_COL] = pd.to_datetime(
        data[DATE_COL], errors="raise"
    )

    if data[KEY].isna().any().any():
        raise ValueError("Null values found in series keys")

    if not data[DATE_COL].eq(
        data[DATE_COL].dt.normalize()
    ).all():
        raise ValueError("Dates must be daily timestamps")

    data = data.sort_values(
        SERIES + [DATE_COL]
    ).reset_index(drop=True)

    if data.duplicated(KEY).any():
        raise ValueError("Duplicate series-date keys found")

    gaps = (
        data.groupby(
            SERIES,
            sort=False,
            observed=True,
        )[DATE_COL]
        .diff()
        .dropna()
    )

    if not gaps.eq(pd.Timedelta(days=1)).all():
        raise ValueError(
            "Found gaps in daily series. Check cleaning pipeline."
        )

    for col in CATEGORICAL_COLUMNS:
        if col in data.columns:
            data[col] = data[col].astype("category")

    return data


def check_no_forbidden(feature_cols) -> None:
    """Reject forbidden raw columns from model feature lists."""

    forbidden = {
        col.casefold() for col in FORBIDDEN_COLUMNS
    }

    bad = sorted({
        col for col in feature_cols
        if col.casefold() in forbidden
    })

    if bad:
        raise ValueError(
            f"Forbidden columns used as features: {bad}"
        )
