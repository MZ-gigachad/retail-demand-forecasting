import numpy as np
import pandas as pd
import pytest

from src.evaluation.backtest import split_blocks
from src.models.prophet_model import ProphetForecaster

PARAMS = {
    "yearly_seasonality": False,
    "uncertainty_samples": 100,
}


@pytest.fixture
def seasonal_data():
    block = split_blocks("val")[0]

    dates = pd.date_range(
        pd.Timestamp(block["origin"]) - pd.Timedelta(days=179),
        block["end"],
    )

    data = pd.DataFrame({
        "ds": dates,
        "y": 100.0 + 30.0 * (
            dates.dayofweek == 5
        ).astype(float),
        "unique_id": "synthetic_total",
        "level": "total",
    })

    return data, block


@pytest.fixture(scope="function")
def fitted(seasonal_data):
    data, block = seasonal_data

    history = data.loc[
        data["ds"].le(block["origin"])
    ]

    return ProphetForecaster(PARAMS).fit(history)


def test_weekly_peak(fitted, seasonal_data):
    _, block = seasonal_data

    future = pd.DataFrame({
        "ds": pd.date_range(block["start"], block["end"])
    })

    result = fitted.predict(future)

    means = result.groupby(
        result["ds"].dt.dayofweek
    )["pred"].mean()

    assert means.idxmax() == 5


def test_future_target_poisoning(seasonal_data):
    data, block = seasonal_data

    original = ProphetForecaster(
        PARAMS
    ).backtest_one(data, block)

    poisoned = data.copy()

    poisoned.loc[
        poisoned["ds"].gt(block["origin"]),
        "y",
    ] = 1e9

    changed = ProphetForecaster(
        PARAMS
    ).backtest_one(poisoned, block)

    np.testing.assert_allclose(
        original["pred"],
        changed["pred"],
        rtol=0,
        atol=1e-8,
    )


def test_block_schema(seasonal_data):
    data, block = seasonal_data

    result = ProphetForecaster(
        PARAMS
    ).backtest_one(data, block)

    assert len(result) == 30
    assert result["lead_time"].tolist() == list(range(1, 31))
    assert result["origin"].eq(block["origin"]).all()
    assert result["split"].eq("val").all()
    assert result["pred"].ge(0).all()
    assert result["pred_lo"].le(result["pred"]).all()
    assert result["pred_hi"].ge(result["pred"]).all()
    assert result["forecast_horizon"].eq(30).all()
    assert result["h_model"].value_counts().to_dict() == {
        7: 7, 14: 7, 30: 16
    }
    assert "y" not in result.columns
    assert "y_raw" not in result.columns


def test_serialization(fitted, seasonal_data, tmp_path):
    _, block = seasonal_data

    future = pd.DataFrame({
        "ds": pd.date_range(block["start"], block["end"])
    })

    before = fitted.predict(future)

    path = fitted.save(tmp_path / "prophet.json")
    restored = ProphetForecaster.load(path)

    after = restored.predict(future)

    np.testing.assert_allclose(
        before[["pred", "pred_lo", "pred_hi"]],
        after[["pred", "pred_lo", "pred_hi"]],
        rtol=0,
        atol=1e-8,
    )

    assert restored.fit_end == fitted.fit_end


def test_missing_regressor(seasonal_data):
    data, _ = seasonal_data

    model = ProphetForecaster(
        PARAMS, regressors=["promotion"]
    )

    with pytest.raises(ValueError, match="Missing columns"):
        model.fit(data)


def test_nonfinite_target(seasonal_data):
    data, _ = seasonal_data
    data.loc[0, "y"] = np.nan

    with pytest.raises(ValueError, match="Non-finite"):
        ProphetForecaster(PARAMS).fit(data)


def test_duplicate_dates(seasonal_data):
    data, _ = seasonal_data
    data.loc[1, "ds"] = data.loc[0, "ds"]

    with pytest.raises(ValueError, match="strictly increasing"):
        ProphetForecaster(PARAMS).fit(data)


def test_unsorted_dates(seasonal_data):
    data, _ = seasonal_data

    with pytest.raises(ValueError, match="strictly increasing"):
        ProphetForecaster(PARAMS).fit(data.iloc[::-1])


def test_incomplete_block(seasonal_data):
    data, block = seasonal_data

    with pytest.raises(ValueError, match="Incomplete"):
        ProphetForecaster(PARAMS).backtest_one(
            data.iloc[:-1], block
        )


def test_prediction_before_fit():
    model = ProphetForecaster(PARAMS)

    with pytest.raises(RuntimeError, match="not been fitted"):
        model.predict(periods=30)


def test_prediction_before_cutoff(fitted):
    with pytest.raises(ValueError, match="training cutoff"):
        fitted.predict(pd.DataFrame({
            "ds": [fitted.fit_end]
        }))


def test_test_rows_rejected(seasonal_data):
    data, block = seasonal_data
    data["split"] = "test"

    with pytest.raises(PermissionError):
        ProphetForecaster(PARAMS).backtest_one(data, block)


def test_negative_targets(seasonal_data):
    data, _ = seasonal_data
    data.loc[0, "y"] = -1

    with pytest.raises(ValueError, match="Negative"):
        ProphetForecaster(PARAMS).fit(data)


def test_legacy_interface(seasonal_data):
    data, block = seasonal_data

    history = data.loc[
        data["ds"].le(block["origin"])
    ]

    model = ProphetForecaster(
        config=PARAMS
    ).fit(history)

    result = model.predict(periods=30)

    assert len(result) == len(history) + 30

    assert list(result.columns) == [
        "ds", "yhat", "yhat_lower", "yhat_upper"
    ]

    assert len(model.predict(30)) == len(result)


def test_origin_guard(seasonal_data):
    data, block = seasonal_data

    with pytest.raises(ValueError, match="exceeds origin"):
        ProphetForecaster(PARAMS).fit(
            data, origin=block["origin"]
        )


def test_conditional_regressor_guard(seasonal_data):
    data, block = seasonal_data

    data["promotion"] = 0

    model = ProphetForecaster(
        PARAMS, regressors=["promotion"]
    )

    with pytest.raises(PermissionError, match="conditional"):
        model.backtest_one(data, block)


def test_test_period_without_split_column(seasonal_data):
    data, block = seasonal_data

    extra = data.iloc[[-1]].copy()
    extra["ds"] = pd.Timestamp("2015-09-19")

    data = pd.concat(
        [data, extra], ignore_index=True
    )

    with pytest.raises(PermissionError):
        ProphetForecaster(PARAMS).backtest_one(data, block)
