import numpy as np
import pandas as pd
import pytest

from src.models.prophet_batch import (
    seasonal_naive_forecast,
    series_params,
)


@pytest.fixture
def history():
    return pd.DataFrame({
        "ds": pd.date_range("2015-05-15", periods=7),
        "y": np.arange(1, 8, dtype=float),
    })


def test_fallback_repeats_week(history):
    future = pd.DataFrame({
        "ds": pd.date_range("2015-05-22", periods=120)
    })

    result = seasonal_naive_forecast(history, future)

    expected = np.resize(
        np.arange(1, 8, dtype=float), 120
    )

    np.testing.assert_array_equal(
        result["pred"], expected
    )


def test_fallback_no_fake_intervals(history):
    future = pd.DataFrame({
        "ds": pd.date_range("2015-05-22", periods=30)
    })

    result = seasonal_naive_forecast(history, future)

    assert result["pred_lo"].isna().all()
    assert result["pred_hi"].isna().all()


def test_fallback_insufficient_history(history):
    future = pd.DataFrame({
        "ds": [pd.Timestamp("2015-05-22")]
    })

    with pytest.raises(ValueError, match="seven"):
        seasonal_naive_forecast(
            history.iloc[1:], future
        )


def test_fallback_rejects_past_dates(history):
    future = pd.DataFrame({
        "ds": [pd.Timestamp("2015-05-21")]
    })

    with pytest.raises(ValueError, match="follow origin"):
        seasonal_naive_forecast(history, future)


def test_fallback_rejects_negative_values(history):
    history.loc[0, "y"] = -1

    future = pd.DataFrame({
        "ds": [pd.Timestamp("2015-05-22")]
    })

    with pytest.raises(ValueError, match="Invalid"):
        seasonal_naive_forecast(history, future)


def test_aggregate_yearly_configuration(history):
    assert series_params(
        "total", history
    )["yearly_seasonality"] == 10


def test_short_individual_yearly_disabled(history):
    assert series_params(
        "series", history
    )["yearly_seasonality"] is False


def test_long_individual_yearly_order():
    history = pd.DataFrame({
        "ds": pd.date_range("2011-01-01", periods=1000)
    })

    assert series_params(
        "series", history
    )["yearly_seasonality"] == 5
