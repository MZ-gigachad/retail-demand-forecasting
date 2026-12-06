import numpy as np
import pandas as pd
import pytest

from src.models.prophet_backtest import (
    matched_baselines,
    verify_exact_keys,
)


@pytest.fixture
def history():
    return pd.DataFrame({
        "ds": pd.date_range("2015-04-24", periods=28),
        "y": np.arange(1, 29, dtype=float),
    })


@pytest.fixture
def future():
    return pd.DataFrame({
        "ds": pd.date_range("2015-05-22", periods=30),
    })


def test_seasonal_naive(history, future):
    result = matched_baselines(history, future)

    expected = np.resize(
        np.arange(22, 29, dtype=float), 30
    )

    np.testing.assert_array_equal(
        result["seasonal_naive"], expected
    )


def test_trailing_mean(history, future):
    result = matched_baselines(history, future)

    assert result["trailing_mean_28"].eq(14.5).all()


def test_same_weekday_mean(history, future):
    result = matched_baselines(history, future)

    assert result["same_dow_mean_4w"].iloc[0] == 11.5
    assert result["same_dow_mean_4w"].iloc[6] == 17.5


def test_insufficient_history(history, future):
    with pytest.raises(ValueError, match="28"):
        matched_baselines(history.iloc[1:], future)


def test_noncontinuous_history(history, future):
    history.loc[0, "ds"] -= pd.Timedelta(days=1)

    with pytest.raises(ValueError, match="Noncontinuous"):
        matched_baselines(history, future)


def test_exact_keys_order_invariant():
    frame = pd.DataFrame({"id": ["a", "b"]})

    verify_exact_keys(
        frame, frame.iloc[::-1], ["id"]
    )


def test_missing_keys_rejected():
    frame = pd.DataFrame({"id": ["a", "b"]})

    with pytest.raises(ValueError, match="differ"):
        verify_exact_keys(
            frame.iloc[:1], frame, ["id"]
        )


def test_duplicate_keys_rejected():
    frame = pd.DataFrame({"id": ["a", "a"]})

    with pytest.raises(ValueError, match="Duplicate"):
        verify_exact_keys(frame, frame, ["id"])


def test_different_keys_rejected():
    actual = pd.DataFrame({"id": ["a", "b"]})
    expected = pd.DataFrame({"id": ["a", "c"]})

    with pytest.raises(ValueError, match="differ"):
        verify_exact_keys(actual, expected, ["id"])
