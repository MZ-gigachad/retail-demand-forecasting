import pandas as pd
import pytest

from src.models.prophet_final_comparison import (
    final_params,
    selected_candidate,
    training_history,
)


def test_aggregate_candidate():
    assert selected_candidate("total") == "raw_grid_winner"


def test_series_candidate():
    assert (
        selected_candidate("series")
        == "regularized_grid_winner"
    )


def test_final_uncertainty_samples():
    history = pd.DataFrame({
        "ds": pd.date_range("2011-01-01", periods=1000)
    })

    params = final_params("total", history)

    assert params["uncertainty_samples"] == 1000
    assert params["interval_width"] == 0.9
    assert params["yearly_seasonality"] == 15


def test_future_targets_excluded():
    data = pd.DataFrame({
        "ds": pd.date_range("2015-05-19", periods=5),
        "y": [1, 2, 3, 999999, 999999],
    })

    history = training_history(
        data, pd.Timestamp("2015-05-21")
    )

    assert len(history) == 3
    assert history["y"].max() == 3


def test_missing_origin_rejected():
    data = pd.DataFrame({
        "ds": [pd.Timestamp("2015-05-19")],
        "y": [1],
    })

    with pytest.raises(ValueError, match="reach origin"):
        training_history(
            data, pd.Timestamp("2015-05-21")
        )


def test_future_poisoning_invariance():
    data = pd.DataFrame({
        "ds": pd.date_range("2015-05-19", periods=5),
        "y": [1, 2, 3, 4, 5],
    })

    origin = pd.Timestamp("2015-05-21")

    original = training_history(data, origin)

    data.loc[data["ds"].gt(origin), "y"] = 999999

    poisoned = training_history(data, origin)

    pd.testing.assert_frame_equal(original, poisoned)
