import numpy as np
import pandas as pd
import pytest

from src.evaluation.backtest import split_blocks
from src.evaluation.baselines import BASELINE_NAMES
from src.evaluation.rolling_baselines import (
    bucketed_legacy_baselines,
    origin_aligned_baselines,
)


@pytest.fixture
def baseline_data():
    origin = pd.Timestamp("2015-05-21")

    history = pd.DataFrame({
        "Date": pd.date_range(
            end=origin, periods=28
        ),
        "Store_ID": "S1",
        "Product_ID": "P1",
        "Units_Sold": np.arange(1, 29),
    })

    index = pd.DataFrame({
        "Date": pd.date_range(
            "2015-05-22", periods=30
        ),
        "Store_ID": "S1",
        "Product_ID": "P1",
        "split": "val",
    })

    return history, index, split_blocks("val")


def test_origin_baseline_coverage(baseline_data):
    history, index, blocks = baseline_data

    result = origin_aligned_baselines(
        history, index, blocks
    )

    assert len(result) == 30
    assert result["lead_time"].tolist() == list(range(1, 31))


def test_trailing_mean(baseline_data):
    result = origin_aligned_baselines(*baseline_data)

    assert result["trailing_mean_28"].eq(14.5).all()


def test_seasonal_naive(baseline_data):
    result = origin_aligned_baselines(*baseline_data)

    expected = np.resize(
        np.arange(22, 29), 30
    )

    np.testing.assert_allclose(
        result["seasonal_naive"],
        expected,
    )


def test_same_weekday_mean(baseline_data):
    result = origin_aligned_baselines(*baseline_data)

    expected = np.resize(
        np.arange(11.5, 18.5), 30
    )

    np.testing.assert_allclose(
        result["same_dow_mean_4w"],
        expected,
    )


def test_future_poisoning(baseline_data):
    history, index, blocks = baseline_data

    original = origin_aligned_baselines(
        history, index, blocks
    )

    future = index.drop(columns="split").copy()
    future["Units_Sold"] = 999999

    poisoned = pd.concat(
        [history, future],
        ignore_index=True,
    )

    changed = origin_aligned_baselines(
        poisoned, index, blocks
    )

    pd.testing.assert_frame_equal(original, changed)


def test_missing_history_rejected(baseline_data):
    history, index, blocks = baseline_data

    with pytest.raises(ValueError, match="Incomplete"):
        origin_aligned_baselines(
            history.iloc[1:], index, blocks
        )


def test_legacy_bucket_selection(baseline_data):
    _, index, blocks = baseline_data

    frames = {}

    for h in (7, 14, 30):
        frame = index.copy()
        frame["horizon"] = h
        frame["forecast_origin"] = (
            frame["Date"] - pd.Timedelta(days=h)
        )

        for name in BASELINE_NAMES:
            frame[name] = float(h)

        frames[h] = frame

    result = bucketed_legacy_baselines(
        index, frames, blocks
    )

    expected = [7] * 7 + [14] * 7 + [30] * 16

    for name in BASELINE_NAMES:
        assert result[name].tolist() == expected

    assert result["forecast_origin"].le(
        result["origin"]
    ).all()


def test_test_split_rejected(baseline_data):
    history, index, blocks = baseline_data

    index["split"] = "test"

    with pytest.raises(PermissionError):
        origin_aligned_baselines(
            history, index, blocks
        )
