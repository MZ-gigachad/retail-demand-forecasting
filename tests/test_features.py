"""Automated tests for horizon-aware feature engineering."""

import numpy as np
import pandas as pd
import pytest

from src.config import CFG

from src.features.base import (
    prepare,
    check_no_forbidden,
)

from src.features.registry import (
    REGISTRY,
    clear_registry,
)

from src.features.time_features import add_time_features
from src.features.lag_features import add_lag_features
from src.features.rolling_features import add_rolling_features


CFG_FEATURES = CFG["features"]


@pytest.fixture(autouse=True)
def reset_registry():
    clear_registry()
    yield
    clear_registry()


@pytest.fixture
def sales():

    dates = pd.date_range(
        "2024-01-01",
        periods=100,
        freq="D",
    )

    frames = []

    for store, product, multiplier in [
        ("S1", "P1", 1),
        ("S1", "P2", 10),
        ("S2", "P1", 100),
    ]:

        frames.append(
            pd.DataFrame({
                "Date": dates,
                "Store_ID": store,
                "Product_ID": product,
                "Units_Sold": (
                    np.arange(1, 101) * multiplier
                ),
            })
        )

    return prepare(
        pd.concat(frames, ignore_index=True)
    )


def test_prepare_sorts_rows(sales):

    shuffled = sales.sample(
        frac=1,
        random_state=42,
    )

    result = prepare(shuffled)

    pd.testing.assert_frame_equal(
        result.reset_index(drop=True),
        sales.reset_index(drop=True),
    )


def test_prepare_rejects_duplicate_keys(sales):

    duplicate = pd.concat(
        [sales, sales.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError):
        prepare(duplicate)


def test_prepare_rejects_date_gaps(sales):

    incomplete = sales.drop(
        sales.index[10]
    )

    with pytest.raises(ValueError):
        prepare(incomplete)


@pytest.mark.parametrize(
    "horizon", [1, 7, 14, 30]
)
def test_lag_values(sales, horizon):

    result = add_lag_features(
        sales,
        CFG_FEATURES,
        offset=horizon - 1,
    )

    grouped = sales.groupby(
        ["Store_ID", "Product_ID"],
        observed=True,
    )["Units_Sold"]

    for lag in [1, 7, 14, 21, 28]:

        expected = grouped.shift(
            lag + horizon - 1
        ).astype("float32")

        pd.testing.assert_series_equal(
            result[f"lag_{lag}"],
            expected,
            check_names=False,
        )


@pytest.mark.parametrize(
    "horizon", [1, 7, 14, 30]
)
def test_rolling_means(sales, horizon):

    result = add_rolling_features(
        sales,
        CFG_FEATURES,
        offset=horizon - 1,
    )

    grouped = sales.groupby(
        ["Store_ID", "Product_ID"],
        observed=True,
    )["Units_Sold"]

    for window in [7, 14, 28]:

        expected = grouped.transform(
            lambda s: s.shift(horizon)
            .rolling(
                window,
                min_periods=window,
            ).mean()
        ).astype("float32")

        pd.testing.assert_series_equal(
            result[f"rolling_mean_{window}"],
            expected,
            check_names=False,
        )


def test_rolling_excludes_current_target(sales):

    original = add_rolling_features(
        sales,
        CFG_FEATURES,
        offset=0,
    )

    changed = sales.copy()

    index = changed.index[50]

    changed.loc[index, "Units_Sold"] = 999999

    clear_registry()

    modified = add_rolling_features(
        changed,
        CFG_FEATURES,
        offset=0,
    )

    for name in REGISTRY:

        np.testing.assert_allclose(
            original.loc[index, name],
            modified.loc[index, name],
            equal_nan=True,
        )


def test_series_isolation(sales):

    result = add_lag_features(
        sales,
        CFG_FEATURES,
        offset=0,
    )

    first = result.groupby(
        ["Store_ID", "Product_ID"],
        observed=True,
    ).head(1)

    assert first["lag_1"].isna().all()

    second = result.groupby(
        ["Store_ID", "Product_ID"],
        observed=True,
    ).nth(1)

    assert sorted(
        second["lag_1"].tolist()
    ) == [1, 10, 100]


@pytest.mark.parametrize(
    "horizon", [1, 7, 14, 30]
)
def test_historical_registry_shifted(
    sales, horizon
):

    result = add_lag_features(
        sales,
        CFG_FEATURES,
        offset=horizon - 1,
    )

    result = add_rolling_features(
        result,
        CFG_FEATURES,
        offset=horizon - 1,
    )

    assert len(REGISTRY) == 20

    for name, spec in REGISTRY.items():

        assert name in result.columns
        assert spec.availability == "H"
        assert spec.horizon_shifted
        assert spec.warmup_days >= horizon

    check_no_forbidden(list(REGISTRY))


@pytest.mark.parametrize(
    "column",
    [
        "Units_Sold",
        "units_sold",
        "Revenue",
        "Inventory",
        "Stockout_Flag",
        "Temperature",
        "Rainfall_mm",
        "Dormant_Flag",
        "Units_Sold_Raw",
    ],
)
def test_forbidden_columns(column):

    with pytest.raises(ValueError):
        check_no_forbidden([column])


def test_safe_feature_names():

    check_no_forbidden([
        "lag_1",
        "rolling_mean_7",
        "inv_lag_1",
        "temp_normal",
    ])


def test_time_features(sales):

    result = add_time_features(
        sales,
        CFG_FEATURES,
    )

    dates = result["Date"]

    assert len(REGISTRY) == 20

    np.testing.assert_array_equal(
        result["day_of_week"],
        dates.dt.dayofweek,
    )

    np.testing.assert_array_equal(
        result["is_weekend"],
        dates.dt.dayofweek.ge(5).astype(int),
    )

    np.testing.assert_array_equal(
        result["month"],
        dates.dt.month,
    )

    np.testing.assert_array_equal(
        result["day_of_year"],
        dates.dt.dayofyear,
    )

    assert result["series_age_days"].min() == 0
    assert result["series_age_days"].max() == 99

    for name, spec in REGISTRY.items():

        assert spec.availability == "K"
        assert not spec.horizon_shifted
        assert result[name].notna().all()


@pytest.mark.parametrize(
    "horizon", [1, 7, 14, 30]
)
def test_target_preserved(sales, horizon):

    original = sales["Units_Sold"].copy()

    result = add_lag_features(
        sales,
        CFG_FEATURES,
        offset=horizon - 1,
    )

    result = add_rolling_features(
        result,
        CFG_FEATURES,
        offset=horizon - 1,
    )

    pd.testing.assert_series_equal(
        result["Units_Sold"],
        original,
    )

    pd.testing.assert_series_equal(
        sales["Units_Sold"],
        original,
    )


from src.features.holiday_features import (
    days_since_last,
    days_to_next,
)

from src.features.business_features import (
    add_price_promo_features,
    add_inventory_features,
)

from src.features.external_features import (
    fit_climatology,
    add_weather_features,
)

from src.features.build_features import make_future_frame


@pytest.fixture
def business_sales(sales):

    df = sales.copy()

    df["Category"] = "Grocery"
    df["Department"] = "Food"
    df["City"] = "Bengaluru"

    df["Price"] = 100.0
    df["Regular_Price"] = 100.0
    df["Discount_Pct"] = 0.0
    df["Promotion"] = 0

    df["Inventory"] = 100.0
    df["Stockout_Flag"] = 0

    df["Temperature"] = (
        25.0 + df["Date"].dt.dayofyear / 100
    )

    df["Rainfall_mm"] = 2.0
    df["Price_Imputed"] = 0

    return prepare(df)


@pytest.mark.parametrize("offset", [0, 6, 13, 29])
def test_temporal_target_perturbation(sales, offset):

    changed = sales.copy()

    date = pd.Timestamp("2024-02-15")

    changed.loc[
        changed["Date"].eq(date),
        "Units_Sold"
    ] += 10000

    def build(df):

        clear_registry()

        result = add_lag_features(
            df, CFG_FEATURES, offset=offset
        )

        return add_rolling_features(
            result, CFG_FEATURES, offset=offset
        )

    original = build(sales)
    modified = build(changed)

    safe = original["Date"].le(
        date + pd.Timedelta(days=offset)
    )

    names = list(REGISTRY)

    pd.testing.assert_frame_equal(
        original.loc[safe, names],
        modified.loc[safe, names],
    )

    affected = original["Date"].eq(
        date + pd.Timedelta(days=offset + 1)
    )

    assert (
        modified.loc[affected, "lag_1"]
        > original.loc[affected, "lag_1"]
    ).all()


@pytest.mark.parametrize("offset", [0, 29])
def test_inventory_perturbation(
    business_sales, offset
):

    changed = business_sales.copy()

    date = pd.Timestamp("2024-02-15")

    changed.loc[
        changed["Date"].eq(date),
        "Inventory"
    ] = 0

    changed.loc[
        changed["Date"].eq(date),
        "Stockout_Flag"
    ] = 1

    def build(df):

        clear_registry()

        result = add_rolling_features(
            df, CFG_FEATURES, offset=offset
        )

        return add_inventory_features(
            result, CFG_FEATURES, offset=offset
        )

    original = build(business_sales)
    modified = build(changed)

    names = [
        name for name, spec in REGISTRY.items()
        if spec.group == "inventory"
    ]

    safe = original["Date"].le(
        date + pd.Timedelta(days=offset)
    )

    pd.testing.assert_frame_equal(
        original.loc[safe, names],
        modified.loc[safe, names],
    )


def test_holiday_distances():

    dates = pd.Series(pd.date_range(
        "2024-01-01", periods=7
    ))

    events = pd.DatetimeIndex([
        "2024-01-03",
        "2024-01-06",
    ])

    np.testing.assert_array_equal(
        days_since_last(dates, events, cap=60),
        [60, 60, 0, 1, 2, 0, 1],
    )

    np.testing.assert_array_equal(
        days_to_next(dates, events, cap=60),
        [2, 1, 0, 2, 1, 0, 60],
    )


def test_promotion_run_resets(business_sales):

    df = business_sales.copy()

    mask = df["Date"].between(
        "2024-01-05", "2024-01-07"
    )

    df.loc[mask, "Promotion"] = 1
    df.loc[mask, "Price"] = 80.0
    df.loc[mask, "Discount_Pct"] = 0.2

    result = add_price_promo_features(
        df, CFG_FEATURES, offset=0
    )

    series = result.loc[
        result["Store_ID"].eq("S1")
        & result["Product_ID"].eq("P1")
    ]

    assert series["promo_run_length"].iloc[
        :9
    ].tolist() == [0, 0, 0, 0, 1, 2, 3, 0, 0]


def test_climatology_training_cutoff(
    business_sales
):

    cutoff = pd.Timestamp("2024-03-01")

    changed = business_sales.copy()

    future = changed["Date"].gt(cutoff)

    changed.loc[future, "Temperature"] = 45.0
    changed.loc[future, "Rainfall_mm"] = 100.0

    original = fit_climatology(
        business_sales, fit_end=cutoff
    )

    modified = fit_climatology(
        changed, fit_end=cutoff
    )

    pd.testing.assert_frame_equal(
        original, modified
    )


@pytest.mark.parametrize("offset", [0, 29])
def test_weather_temporal_safety(
    business_sales, offset
):

    cutoff = pd.Timestamp("2024-02-01")
    date = pd.Timestamp("2024-02-15")

    climatology = fit_climatology(
        business_sales, fit_end=cutoff
    )

    changed = business_sales.copy()

    changed.loc[
        changed["Date"].eq(date),
        "Temperature"
    ] = 45.0

    changed.loc[
        changed["Date"].eq(date),
        "Rainfall_mm"
    ] = 100.0

    original = add_weather_features(
        business_sales,
        CFG_FEATURES,
        climatology,
        offset=offset,
    )

    clear_registry()

    modified = add_weather_features(
        changed,
        CFG_FEATURES,
        climatology,
        offset=offset,
    )

    safe = original["Date"].le(
        date + pd.Timedelta(days=offset)
    )

    names = list(REGISTRY)

    pd.testing.assert_frame_equal(
        original.loc[safe, names],
        modified.loc[safe, names],
    )


@pytest.mark.parametrize("horizon", [1, 7, 14, 30])
def test_future_frame(business_sales, horizon):

    origin = business_sales["Date"].max()

    result = make_future_frame(
        business_sales,
        horizon_days=horizon,
    )

    future = result.loc[
        result["Date"].gt(origin)
    ]

    assert len(future) == 3 * horizon

    assert future["Date"].max() == (
        origin + pd.Timedelta(days=horizon)
    )

    historical_inputs = [
        "Units_Sold",
        "Inventory",
        "Stockout_Flag",
        "Temperature",
        "Rainfall_mm",
    ]

    assert future[
        historical_inputs
    ].isna().all().all()

    assert future["Price"].eq(100).all()
    assert future["Promotion"].eq(0).all()
    assert future["Discount_Pct"].eq(0).all()

    assert not result.duplicated([
        "Store_ID",
        "Product_ID",
        "Date",
    ]).any()

    assert result.attrs[
        "planned_features_verified"
    ] is False

    clear_registry()

    features = add_lag_features(
        result,
        CFG_FEATURES,
        offset=horizon - 1,
    )

    features = add_rolling_features(
        features,
        CFG_FEATURES,
        offset=horizon - 1,
    )

    future_features = features.loc[
        features["Date"].gt(origin)
    ]

    assert future_features["lag_1"].notna().all()

    assert future_features[
        "rolling_mean_28"
    ].notna().all()


@pytest.mark.parametrize(
    "horizon", [0, -1, True, 1.5]
)
def test_invalid_future_horizon(
    business_sales, horizon
):

    with pytest.raises(ValueError):

        make_future_frame(
            business_sales,
            horizon_days=horizon,
        )
