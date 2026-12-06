import pandas as pd
import pytest

from src.models.prophet_confirmation import (
    CANDIDATES,
    calculate_metrics,
    candidate_params,
    rank_candidates,
)


def history(days):
    return pd.DataFrame({
        "ds": pd.date_range(
            "2011-01-01", periods=days
        )
    })


def test_three_candidates():
    assert len(CANDIDATES) == 3


def test_aggregate_yearly_order():
    params = candidate_params(
        "original_v8b", "total", history(1000)
    )

    assert params["yearly_seasonality"] == 15


def test_short_series_yearly_disabled():
    params = candidate_params(
        "raw_grid_winner", "series", history(500)
    )

    assert params["yearly_seasonality"] is False


def test_long_series_yearly_order():
    params = candidate_params(
        "regularized_grid_winner",
        "series",
        history(1000),
    )

    assert params["yearly_seasonality"] == 5


def test_uncertainty_restored():
    params = candidate_params(
        "original_v8b", "total", history(1000)
    )

    assert params["interval_width"] == 0.9
    assert params["uncertainty_samples"] == 300


def test_metric_values():
    frame = pd.DataFrame({
        "y_raw": [10, 20],
        "pred": [12, 18],
        "pred_lo": [8, 16],
        "pred_hi": [14, 22],
    })

    result = calculate_metrics(frame)

    assert result["WMAPE"] == pytest.approx(4 / 30)
    assert result["MAE"] == 2
    assert result["Bias"] == 0
    assert result["coverage_pct"] == 100


def test_arenas_kept_separate():
    levels = [
        "total", "category", "store",
        "store_category", "series",
    ]

    frame = pd.DataFrame({
        "variant": ["example"] * 5,
        "level": levels,
        "WMAPE": [0.1, 0.2, 0.3, 0.4, 0.8],
        "MAE": [1, 2, 3, 4, 5],
        "Bias": [0, 0, 0, 0, 0],
    })

    result = rank_candidates(frame).iloc[0]

    assert result["aggregate_WMAPE"] == pytest.approx(
        0.25
    )

    assert result["series_WMAPE"] == pytest.approx(
        0.8
    )
