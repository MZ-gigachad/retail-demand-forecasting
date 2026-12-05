"""Price, promotion, inventory and static features."""

from numbers import Integral

import numpy as np
import pandas as pd

from src.config import DATE_COL
from src.features.base import SERIES
from src.features.registry import register


def add_price_promo_features(
    df: pd.DataFrame,
    cfg: dict,
    offset: int,
) -> pd.DataFrame:

    """Add planned business and historical promotion features."""

    if (
        isinstance(offset, bool)
        or not isinstance(offset, Integral)
        or offset < 0
    ):
        raise ValueError("Offset must be a non-negative integer")

    required = [
        "Price",
        "Regular_Price",
        "Discount_Pct",
        "Promotion",
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing business columns: {sorted(missing)}")

    if df[required].isna().any().any():
        raise ValueError("Missing price or promotion plan values")

    if not np.isfinite(df[required].to_numpy()).all():
        raise ValueError("Nonfinite business values")

    if (
        df["Price"].le(0).any()
        or df["Regular_Price"].le(0).any()
    ):
        raise ValueError("Prices must be positive")

    if not df["Discount_Pct"].between(0, 1).all():
        raise ValueError("Discounts must be between zero and one")

    if not df["Promotion"].isin([0, 1]).all():
        raise ValueError("Promotion must be binary")

    cap = cfg["holiday_distance_cap"]
    n = cfg["promo_lookahead_days"]

    if (
        isinstance(cap, bool)
        or not isinstance(cap, Integral)
        or not 1 <= cap <= 32767
    ):
        raise ValueError("Invalid promotion distance cap")

    if n != 7:
        raise ValueError("Expected seven-day promotion lookahead")

    data = df.copy()

    keys = [data[col] for col in SERIES]

    def add_feature(
        name,
        values,
        description,
        availability="P",
        warmup=0,
        dtype="float32",
    ):

        data[name] = values.astype(dtype)

        register(
            name=name,
            group="business",
            availability=availability,
            horizon_shifted=(availability == "H"),
            warmup_days=warmup,
            models=("catboost", "lstm"),
            description=description,
        )

    # 1. Selling price

    add_feature(
        "price",
        data["Price"],
        "Selling price on target date.",
    )

    # 2. Regular reference price

    add_feature(
        "regular_price",
        data["Regular_Price"],
        "Reference selling price on target date.",
    )

    # 3. Discount percentage

    add_feature(
        "discount_pct",
        data["Discount_Pct"],
        "Discount fraction on target date.",
    )

    # 4. Price ratio

    add_feature(
        "price_ratio",
        data["price"] / data["regular_price"],
        "Selling price divided by reference price.",
    )

    # 5. Seven-day price change

    previous_price = data.groupby(
        SERIES,
        sort=False,
        observed=True,
    )["price"].shift(7)

    add_feature(
        "price_change_7d",
        data["price"] / previous_price - 1,
        "Relative price change compared with seven days earlier.",
        warmup=7,
    )

    # 6. Promotion indicator

    add_feature(
        "promotion",
        data["Promotion"],
        "Promotion flag on target date.",
        dtype="int8",
    )

    # 7. Days since last promotion

    last_promo = data[DATE_COL].where(
        data["promotion"].eq(1)
    )

    last_promo = last_promo.groupby(
        keys,
        sort=False,
        observed=True,
    ).ffill()

    distance = (
        data[DATE_COL] - last_promo
    ).dt.days.fillna(cap).clip(upper=cap)

    add_feature(
        "promo_days_since_last",
        distance,
        "Capped days since last promotion, zero on promotion days.",
        dtype="int16",
    )

    # 8. Consecutive promotion days

    promo = data["promotion"]

    previous = promo.groupby(
        keys,
        sort=False,
        observed=True,
    ).shift(1).fillna(0)

    new_spell = (
        promo.eq(1) & previous.eq(0)
    )

    spell_id = new_spell.groupby(
        keys,
        sort=False,
        observed=True,
    ).cumsum()

    run = promo.groupby(
        keys + [spell_id],
        sort=False,
        observed=True,
    ).cumsum()

    run = run.where(promo.eq(1), 0)

    add_feature(
        "promo_run_length",
        run,
        "Consecutive promotion days through target date.",
        dtype="int32",
    )

    # 9. Planned promotions in next seven days

    reversed_promo = promo.iloc[::-1]

    reversed_keys = [
        key.iloc[::-1] for key in keys
    ]

    forward = reversed_promo.groupby(
        reversed_keys,
        sort=False,
        observed=True,
    ).transform(
        lambda s: s.shift(1).rolling(
            n, min_periods=n
        ).sum()
    ).iloc[::-1]

    add_feature(
        "promo_next_7",
        forward,
        "Promotion count over next seven planned days, excluding today.",
    )

    # 10. Historical promotion share

    shifted = promo.groupby(
        keys,
        sort=False,
        observed=True,
    ).shift(1 + offset)

    share = shifted.groupby(
        keys,
        sort=False,
        observed=True,
    ).transform(
        lambda s: s.rolling(
            28, min_periods=28
        ).mean()
    )

    add_feature(
        "promo_share_28",
        share,
        "Share of promotion days in last 28 observable days.",
        availability="H",
        warmup=28 + offset,
    )

    return data


def add_inventory_features(
    df: pd.DataFrame,
    cfg: dict,
    offset: int,
) -> pd.DataFrame:
    """Add horizon-safe historical inventory features."""

    if (
        isinstance(offset, bool)
        or not isinstance(offset, Integral)
        or offset < 0
    ):
        raise ValueError(
            "Offset must be a non-negative integer"
        )

    required = [
        "Inventory",
        "Stockout_Flag",
        "rolling_mean_7",
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing inventory columns: {sorted(missing)}"
        )

    for col in required:

        valid = df[col].dropna()

        if not np.isfinite(valid).all():
            raise ValueError(
                f"Nonfinite inventory input: {col}"
            )

    if df["Inventory"].dropna().lt(0).any():
        raise ValueError(
            "Inventory cannot be negative"
        )

    if not df["Stockout_Flag"].dropna().isin([0, 1]).all():
        raise ValueError(
            "Stockout flags must be binary"
        )

    if df["rolling_mean_7"].dropna().lt(0).any():
        raise ValueError(
            "Historical demand cannot be negative"
        )

    h = 1 + offset

    data = df.copy()

    groups = data.groupby(
        SERIES,
        sort=False,
        observed=True,
    )

    keys = [data[col] for col in SERIES]

    def add_feature(
        name,
        values,
        warmup,
        description,
    ):

        data[name] = values.astype("float32")

        register(
            name=name,
            group="inventory",
            availability="H",
            horizon_shifted=True,
            warmup_days=warmup,
            models=("catboost", "lstm"),
            description=description,
        )

    # Last observable closing inventory.

    inventory = groups["Inventory"].shift(h)

    add_feature(
        "inv_lag_1",
        inventory,
        h,
        "Closing inventory at the historical cutoff.",
    )

    # Last observable stockout status.

    stockout = groups["Stockout_Flag"].shift(h)

    add_feature(
        "stockout_lag_1",
        stockout,
        h,
        "Stockout status at the historical cutoff.",
    )

    # Inventory coverage based on observable demand.
    # Zero historical demand produces undefined coverage.

    demand = data["rolling_mean_7"]

    cover = inventory / demand.where(demand.gt(0))

    add_feature(
        "days_of_cover_lag",
        cover,
        7 + offset,
        "Lagged inventory divided by positive historical "
        "seven-day mean demand; undefined for zero demand.",
    )

    # Historical stockout frequency.

    stockout_rate = stockout.groupby(
        keys,
        sort=False,
        observed=True,
    ).transform(
        lambda s: s.rolling(
            28,
            min_periods=28,
        ).mean()
    )

    add_feature(
        "stockout_rate_28",
        stockout_rate,
        28 + offset,
        "Stockout share over the last 28 observable days.",
    )

    return data


def fit_price_reference(
    df: pd.DataFrame,
    product_master: pd.DataFrame,
    cfg: dict,
    fit_end,
) -> pd.DataFrame:
    """Fit product price references using training data only."""

    if fit_end is None:
        raise ValueError("Explicit fitting cutoff required")

    cutoff = pd.Timestamp(fit_end)

    if pd.isna(cutoff):
        raise ValueError("Invalid fitting cutoff")

    required = [
        DATE_COL,
        "Product_ID",
        "Price",
        "Price_Imputed",
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing price fitting columns: {sorted(missing)}"
        )

    if (
        product_master["Product_ID"].isna().any()
        or not product_master["Product_ID"].is_unique
    ):
        raise ValueError("Invalid product master keys")

    q = cfg["price_tier_quantiles"]

    if isinstance(q, bool) or q != 4:
        raise ValueError("Expected four price tiers")

    train = df.loc[
        pd.to_datetime(df[DATE_COL]).le(cutoff)
        & df["Price_Imputed"].eq(0),
        ["Product_ID", "Price"],
    ].copy()

    if train.empty:
        raise ValueError("No eligible training prices")

    if (
        train["Price"].isna().any()
        or not np.isfinite(train["Price"]).all()
        or train["Price"].le(0).any()
    ):
        raise ValueError("Invalid training prices")

    reference = (
        train.groupby(
            "Product_ID",
            observed=True,
        )["Price"]
        .median()
        .rename("base_price")
    )

    fitted = product_master[
        ["Product_ID", "Category"]
    ].merge(
        reference,
        on="Product_ID",
        how="left",
        validate="one_to_one",
    )

    if fitted["Category"].isna().any():
        raise ValueError("Missing product category")

    if fitted["base_price"].isna().any():
        raise ValueError(
            "Products without training price reference"
        )

    fitted["price_tier"] = -1

    for category, group in fitted.groupby(
        "Category",
        observed=True,
    ):

        prices = group["base_price"]

        edges = prices.quantile(
            np.linspace(0, 1, q + 1)
        )

        if not edges.is_unique:
            raise ValueError(
                f"Duplicate price quartiles: {category}"
            )

        tiers = pd.qcut(
            prices,
            q=q,
            labels=False,
        )

        fitted.loc[
            group.index, "price_tier"
        ] = tiers.astype("int8")

    if not fitted["price_tier"].isin(range(q)).all():
        raise ValueError("Invalid fitted price tiers")

    fitted["base_price"] = fitted[
        "base_price"
    ].astype("float32")

    fitted["price_tier"] = fitted[
        "price_tier"
    ].astype("int8")

    fitted["fit_end"] = cutoff

    return fitted


def add_static_features(
    df: pd.DataFrame,
    product_master: pd.DataFrame,
    store_master: pd.DataFrame,
    price_reference: pd.DataFrame,
) -> pd.DataFrame:
    """Apply master attributes and frozen price references."""

    data = df.copy()

    for master, key in [
        (product_master, "Product_ID"),
        (store_master, "Store_ID"),
        (price_reference, "Product_ID"),
    ]:

        if (
            master[key].isna().any()
            or not master[key].is_unique
        ):
            raise ValueError(
                f"Invalid master keys: {key}"
            )

        if not set(data[key]).issubset(set(master[key])):
            raise ValueError(
                f"Incomplete master coverage: {key}"
            )

    if (
        price_reference["fit_end"].isna().any()
        or price_reference["fit_end"].nunique() != 1
    ):
        raise ValueError("Invalid reference fitting cutoff")

    product_lookup = product_master.set_index(
        "Product_ID"
    )

    store_lookup = store_master.set_index(
        "Store_ID"
    )

    price_lookup = price_reference.set_index(
        "Product_ID"
    )

    product_keys = data["Product_ID"].astype("object")
    store_keys = data["Store_ID"].astype("object")

    expected_category = price_reference[
        "Product_ID"
    ].map(product_lookup["Category"])

    if not expected_category.eq(
        price_reference["Category"]
    ).all():
        raise ValueError("Price reference category mismatch")

    def add_feature(
        name,
        values,
        dtype,
        description,
        availability="S",
        group="static",
    ):

        if values.isna().any():
            raise ValueError(
                f"Missing static feature: {name}"
            )

        data[name] = values.astype(dtype)

        register(
            name=name,
            group=group,
            availability=availability,
            horizon_shifted=False,
            warmup_days=0,
            models=("catboost", "lstm"),
            description=description,
        )

    add_feature(
        "store_id",
        store_keys,
        "category",
        "Store identifier.",
    )

    add_feature(
        "product_id",
        product_keys,
        "category",
        "Product identifier.",
    )

    for col in ["Category", "Department"]:

        values = product_keys.map(product_lookup[col])

        if col in data.columns:
            if not data[col].astype("object").eq(values).all():
                raise ValueError(
                    f"Product master mismatch: {col}"
                )

        add_feature(
            col.lower(),
            values,
            "category",
            f"Product master attribute: {col}.",
        )

    for col in ["City", "Store_Type"]:

        values = store_keys.map(store_lookup[col])

        if col in data.columns:
            if not data[col].astype("object").eq(values).all():
                raise ValueError(
                    f"Store master mismatch: {col}"
                )

        add_feature(
            col.lower(),
            values,
            "category",
            f"Store master attribute: {col}.",
        )

    size = store_keys.map(store_lookup["Size_Sqft"])

    if (
        size.isna().any()
        or not np.isfinite(size).all()
        or size.le(0).any()
        or size.gt(np.iinfo(np.int32).max).any()
        or size.mod(1).ne(0).any()
    ):
        raise ValueError("Invalid store size")

    add_feature(
        "size_sqft",
        size,
        "int32",
        "Store floor area in square feet.",
    )

    base_price = product_keys.map(
        price_lookup["base_price"]
    )

    if (
        base_price.isna().any()
        or not np.isfinite(base_price).all()
        or base_price.le(0).any()
    ):
        raise ValueError("Invalid fitted base price")

    add_feature(
        "base_price",
        base_price,
        "float32",
        "Frozen product median price fitted on training data.",
    )

    tiers = product_keys.map(
        price_lookup["price_tier"]
    )

    if not tiers.isin([0, 1, 2, 3]).all():
        raise ValueError("Invalid price tier")

    add_feature(
        "price_tier",
        tiers,
        "int8",
        "Category-wise quartile of fitted reference prices.",
    )

    price = data["Price"]

    if (
        price.isna().any()
        or not np.isfinite(price).all()
        or price.le(0).any()
    ):
        raise ValueError("Invalid planned selling price")

    ratio = price / data["base_price"]

    if not np.isfinite(ratio).all():
        raise ValueError("Invalid price-to-base ratio")

    add_feature(
        "price_vs_base",
        ratio,
        "float32",
        "Planned selling price divided by fitted base price.",
        availability="P",
        group="business",
    )

    return data

