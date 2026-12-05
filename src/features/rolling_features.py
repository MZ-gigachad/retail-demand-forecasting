"""Rolling statistics and momentum features."""

from numbers import Integral

import numpy as np
import pandas as pd

from src.config import DATE_COL, TARGET_COL
from src.features.base import SERIES
from src.features.registry import register


def add_rolling_features(
    df: pd.DataFrame,
    cfg: dict,
    offset: int,
) -> pd.DataFrame:

    """Add horizon-safe rolling and momentum features."""

    if (
        isinstance(offset, bool)
        or not isinstance(offset, Integral)
        or offset < 0
    ):
        raise ValueError("Offset must be a non-negative integer")

    if cfg["rolling_min_periods"] != "full":
        raise ValueError("Full rolling windows are required")

    data = df.copy()

    h = 1 + offset

    keys = [data[col] for col in SERIES]

    shifted = data.groupby(
        SERIES,
        sort=False,
        observed=True,
    )[TARGET_COL].shift(h)

    gs = shifted.groupby(
        keys,
        sort=False,
        observed=True,
    )

    def add_feature(name, values, warmup, description):

        data[name] = values.astype("float32")

        register(
            name=name,
            group="rolling",
            availability="H",
            horizon_shifted=True,
            warmup_days=warmup,
            models=("catboost", "lstm"),
            description=description,
        )

    # 1. Rolling means

    for w in cfg["rolling_windows"]:

        values = gs.transform(
            lambda s: s.rolling(
                w, min_periods=w
            ).mean()
        )

        add_feature(
            f"rolling_mean_{w}",
            values,
            w + offset,
            f"Mean demand over {w} observable days.",
        )

    # 2. Rolling standard deviations

    for w in cfg["rolling_std_windows"]:

        values = gs.transform(
            lambda s: s.rolling(
                w, min_periods=w
            ).std(ddof=1)
        )

        add_feature(
            f"rolling_std_{w}",
            values,
            w + offset,
            f"Sample standard deviation over {w} observable days.",
        )

    # 3. Rolling maximum

    mw = cfg["rolling_extra"]["max_window"]

    values = gs.transform(
        lambda s: s.rolling(
            mw, min_periods=mw
        ).max()
    )

    add_feature(
        f"rolling_max_{mw}",
        values,
        mw + offset,
        f"Maximum demand over {mw} observable days.",
    )

    # 4. Nonzero sales share

    nw = cfg["rolling_extra"]["nonzero_window"]

    nz = shifted.gt(0).astype(
        "float32"
    ).where(shifted.notna())

    values = nz.groupby(
        keys,
        sort=False,
        observed=True,
    ).transform(
        lambda s: s.rolling(
            nw, min_periods=nw
        ).mean()
    )

    add_feature(
        f"rolling_nonzero_share_{nw}",
        values,
        nw + offset,
        f"Share of positive sales over {nw} observable days.",
    )

    # 5. Coefficient of variation

    eps = 1e-6

    if {
        "rolling_std_28",
        "rolling_mean_28",
    }.issubset(data.columns):

        values = (
            data["rolling_std_28"]
            / (data["rolling_mean_28"] + eps)
        )

        add_feature(
            "rolling_cv_28",
            values,
            28 + offset,
            "Relative variability of observable 28-day demand.",
        )

    # 6. Short-term momentum

    if {
        "rolling_mean_7",
        "rolling_mean_28",
    }.issubset(data.columns):

        values = (
            data["rolling_mean_7"]
            / (data["rolling_mean_28"] + eps)
        )

        add_feature(
            "mean_ratio_7_28",
            values,
            28 + offset,
            "Ratio of observable 7-day to 28-day mean demand.",
        )

    # 7. Exponentially weighted means

    for alpha in cfg["ewm_alphas"]:

        name = f"ewm_{str(alpha).replace('.', '_')}"

        values = gs.transform(
            lambda s: s.ewm(
                alpha=alpha,
                adjust=False,
                min_periods=1,
            ).mean()
        )

        add_feature(
            name,
            values,
            h,
            f"Historical exponentially weighted mean, alpha={alpha}.",
        )

    # 8. Expanding historical mean

    values = gs.transform(
        lambda s: s.expanding(
            min_periods=1
        ).mean()
    )

    add_feature(
        "series_mean_to_date",
        values,
        h,
        "Mean of all observable historical sales.",
    )

    # 9. Days since last observable positive sale

    nz_date = data[DATE_COL].where(
        data[TARGET_COL].gt(0)
    )

    last_sale = nz_date.groupby(
        keys,
        sort=False,
        observed=True,
    ).ffill()

    last_sale = last_sale.groupby(
        keys,
        sort=False,
        observed=True,
    ).shift(h)

    values = (
        data[DATE_COL] - last_sale
    ).dt.days

    add_feature(
        "days_since_last_sale",
        values,
        h,
        "Days from target date to last positive sale known at cutoff. "
        "Missing until first observable positive sale.",
    )

    return data
