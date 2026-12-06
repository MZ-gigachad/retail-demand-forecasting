import numpy as np
import pandas as pd
import pytest

from src.models.prophet_top_down import (
    allocate_forecasts,
    calculate_shares,
)


def sample_data():
    population = pd.DataFrame({
        "Store_ID": ["S1", "S1"],
        "Product_ID": ["P1", "P2"],
        "Category": ["Food", "Food"],
    })

    history = population.assign(
        Date=pd.Timestamp("2015-05-21"),
        Units_Sold=[30, 70],
    )

    return history, population


def test_share_calculation():
    history, population = sample_data()

    shares = calculate_shares(
        history, population, "2015-05-21"
    )

    np.testing.assert_allclose(
        shares["share"], [0.3, 0.7]
    )


def test_share_sum():
    history, population = sample_data()

    shares = calculate_shares(
        history, population, "2015-05-21"
    )

    assert np.isclose(shares["share"].sum(), 1)


def test_zero_group_fallback():
    history, population = sample_data()

    history["Units_Sold"] = 0

    shares = calculate_shares(
        history, population, "2015-05-21"
    )

    np.testing.assert_allclose(
        shares["share"], [0.5, 0.5]
    )

    assert shares["zero_group_fallback"].all()


def test_future_sales_excluded():
    history, population = sample_data()

    original = calculate_shares(
        history, population, "2015-05-21"
    )

    future = history.assign(
        Date=pd.Timestamp("2015-05-22"),
        Units_Sold=[999999, 1],
    )

    poisoned = calculate_shares(
        pd.concat([history, future]),
        population,
        "2015-05-21",
    )

    pd.testing.assert_frame_equal(
        original, poisoned
    )


def test_window_boundary():
    history, population = sample_data()

    old = history.assign(
        Date=pd.Timestamp("2015-04-23"),
        Units_Sold=[100, 0],
    )

    combined = pd.concat([history, old])

    short = calculate_shares(
        combined, population, "2015-05-21", 28
    )

    long = calculate_shares(
        combined, population, "2015-05-21", 56
    )

    np.testing.assert_allclose(
        short["share"], [0.3, 0.7]
    )

    np.testing.assert_allclose(
        long["share"], [0.65, 0.35]
    )


def test_negative_sales_rejected():
    history, population = sample_data()

    history["Units_Sold"] = -1

    with pytest.raises(ValueError):
        calculate_shares(
            history, population, "2015-05-21"
        )


def test_duplicate_population_rejected():
    history, population = sample_data()

    with pytest.raises(ValueError):
        calculate_shares(
            history,
            pd.concat([population, population]),
            "2015-05-21",
        )


def test_forecast_reconciliation():
    history, population = sample_data()

    shares = calculate_shares(
        history, population, "2015-05-21"
    )

    parent = pd.DataFrame({
        "Date": [pd.Timestamp("2015-05-22")],
        "unique_id": ["sc:S1|Food"],
        "pred": [100.0],
        "origin": [pd.Timestamp("2015-05-21")],
        "forecast_origin": [pd.Timestamp("2015-05-21")],
        "block": [0],
        "lead_time": [1],
        "bucket": ["1-7"],
        "h_model": [7],
    })

    result = allocate_forecasts(parent, shares)

    np.testing.assert_allclose(
        result["pred"], [30, 70]
    )

    assert np.isclose(result["pred"].sum(), 100)
