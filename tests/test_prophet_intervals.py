import numpy as np
import pandas as pd
import pytest

from src.models.prophet_intervals import interval_metrics


@pytest.fixture
def frame():
    return pd.DataFrame({
        "y_raw": [5.0, 10.0, 20.0, 2.0],
        "pred": [8.0, 10.0, 10.0, 8.0],
        "pred_lo": [4.0, 5.0, 5.0, 4.0],
        "pred_hi": [12.0, 15.0, 15.0, 12.0],
    })


def test_interval_coverage(frame):
    result = interval_metrics(frame, 0.8)

    assert result["coverage"] == 0.5
    assert result["below_interval"] == 0.25
    assert result["above_interval"] == 0.25


def test_interval_width(frame):
    result = interval_metrics(frame, 0.8)

    assert result["mean_width"] == 9.0
    assert result["median_width"] == 9.0


def test_coverage_gap(frame):
    result = interval_metrics(frame, 0.8)

    assert result["coverage_gap"] == pytest.approx(-0.3)


def test_interval_score(frame):
    result = interval_metrics(frame, 0.8)

    assert result["mean_interval_score"] == pytest.approx(26.5)


def test_inverted_interval_rejected(frame):
    frame.loc[0, "pred_lo"] = 20

    with pytest.raises(ValueError, match="ordering"):
        interval_metrics(frame, 0.8)


def test_negative_interval_rejected(frame):
    frame.loc[0, "pred_lo"] = -1

    with pytest.raises(ValueError, match="Negative"):
        interval_metrics(frame, 0.8)


def test_nonfinite_interval_rejected(frame):
    frame.loc[0, "pred_hi"] = np.nan

    with pytest.raises(ValueError, match="Non-finite"):
        interval_metrics(frame, 0.8)


def test_invalid_nominal_rejected(frame):
    with pytest.raises(ValueError, match="nominal"):
        interval_metrics(frame, 1.0)


def test_empty_interval_rejected(frame):
    with pytest.raises(ValueError, match="Empty"):
        interval_metrics(frame.iloc[:0], 0.8)
