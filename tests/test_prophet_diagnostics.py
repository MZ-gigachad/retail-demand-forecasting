import numpy as np
import pandas as pd
import pytest

from src.models.prophet_diagnostics import (
    block_totals,
    coverage_table,
    residual_acf,
)


def test_acf_lag_zero():
    result = residual_acf(np.arange(120))
    assert len(result) == 36
    assert result[0] == pytest.approx(1.0)


def test_constant_residuals():
    assert np.isnan(residual_acf(np.ones(120))).all()


def test_nonfinite_residuals():
    with pytest.raises(ValueError):
        residual_acf([1, np.nan, 2])


def test_block_totals():
    frame = pd.DataFrame({
        "unique_id": ["a"] * 30,
        "block": [0] * 30,
        "Date": pd.date_range("2015-05-22", periods=30),
        "y_raw": [2] * 30,
        "pred": [3] * 30,
    })

    result = block_totals(frame)

    assert result["y_raw"].iloc[0] == 60
    assert result["pred"].iloc[0] == 90


def test_incomplete_block():
    frame = pd.DataFrame({
        "unique_id": ["a"],
        "block": [0],
        "Date": [pd.Timestamp("2015-05-22")],
        "y_raw": [2],
        "pred": [3],
    })

    with pytest.raises(ValueError, match="Incomplete"):
        block_totals(frame)


def test_coverage_inclusive_bounds():
    frame = pd.DataFrame({
        "level": ["total"] * 4,
        "y_raw": [0, 2, 4, 5],
        "pred_lo": [0] * 4,
        "pred_hi": [4] * 4,
    })

    result = coverage_table(frame, ["level"])

    assert result["coverage"].iloc[0] == 0.75
    assert result["mean_width"].iloc[0] == 4
    assert result["coverage_gap"].iloc[0] == pytest.approx(-0.15)
