import pandas as pd
import pytest

from src.models.prophet_grid import (
    build_grid,
    choose_grid_winner,
)


def test_grid_size():
    assert len(build_grid("V8b")) == 16


def test_yearly_order_preserved():
    for spec in build_grid("V8b").values():
        assert spec["params"]["yearly_seasonality"] == 15


def test_conditional_grid_rejected():
    with pytest.raises(ValueError, match="Conditional"):
        build_grid("V1")


def test_grid_parameter_values():
    grid = build_grid("V8b")

    assert {
        s["params"]["changepoint_prior_scale"]
        for s in grid.values()
    } == {0.01, 0.05, 0.1, 0.5}

    assert {
        s["params"]["seasonality_prior_scale"]
        for s in grid.values()
    } == {1, 10}

    assert {
        s["params"]["holidays_prior_scale"]
        for s in grid.values()
    } == {1, 10}


def test_prefer_regularization_within_tolerance():
    grid = build_grid("V8b")

    table = pd.DataFrame({
        "variant": [
            "cps0.5_sps10_hps10",
            "cps0.01_sps1_hps1",
        ],
        "selection_score": [0.1, 0.1005],
        "MAE": [1, 1],
        "abs_bias": [0, 0],
    })

    assert choose_grid_winner(
        table, grid
    ) == "cps0.01_sps1_hps1"


def test_clear_winner_not_overridden():
    grid = build_grid("V8b")

    table = pd.DataFrame({
        "variant": [
            "cps0.5_sps10_hps10",
            "cps0.01_sps1_hps1",
        ],
        "selection_score": [0.1, 0.12],
        "MAE": [1, 1],
        "abs_bias": [0, 0],
    })

    assert choose_grid_winner(
        table, grid
    ) == "cps0.5_sps10_hps10"
