
import numpy as np
import pandas as pd
import pytest

from src.evaluation.baselines import (
    BASELINE_NAMES,
    build_baselines,
)
from src.evaluation.metrics import (
    bias,
    mae,
    mape,
    report,
    revenue_weighted_report,
    rmse,
    wmape,
)


def make_series():
    return pd.DataFrame({
        "Date": pd.date_range(
            "2020-01-01", periods=200, freq="D"
        ),
        "Store_ID": "S1",
        "Product_ID": "P1",
        "Units_Sold": np.arange(200, dtype=float),
    })


def test_perfect_forecast():
    y = np.array([0, 1, 5, 10])

    assert mae(y, y) == 0
    assert rmse(y, y) == 0
    assert wmape(y, y) == 0
    assert bias(y, y) == 0
    assert mape(y, y) == 0


def test_all_zero_actuals():
    y = np.zeros(5)
    p = np.ones(5)

    assert np.isnan(wmape(y, p))
    assert np.isnan(mape(y, p))
    assert mae(y, p) == 1


def test_known_metrics():
    y = np.array([0, 2, 4])
    p = np.array([1, 3, 2])

    assert mae(y, p) == pytest.approx(4 / 3)
    assert rmse(y, p) == pytest.approx(np.sqrt(2))
    assert wmape(y, p) == pytest.approx(4 / 6)
    assert bias(y, p) == pytest.approx(0)
    assert mape(y, p) == pytest.approx(50)


def test_invalid_metrics():
    with pytest.raises(ValueError):
        wmape([1, 2], [1])

    with pytest.raises(ValueError):
        mae([np.nan], [1])

    with pytest.raises(ValueError):
        rmse([], [])


def test_metric_shuffle():
    df = pd.DataFrame({
        "y": [0, 1, 5, 10, 20],
        "pred": [1, 2, 4, 9, 25],
    })

    a = report(df)
    b = report(df.sample(frac=1, random_state=42))

    for key in a:
        assert a[key] == pytest.approx(b[key])


def test_weighted_metrics():
    result = revenue_weighted_report(
        [1, 2], [2, 4], [10, 20]
    )

    assert result["weighted_WMAPE"] == 1
    assert result["weighted_MAE"] == pytest.approx(50 / 30)


@pytest.mark.parametrize(
    "h,k", [(7, 7), (14, 14), (30, 35)]
)
def test_seasonal_lag(h, k):
    frame = build_baselines(make_series(), h)

    assert frame.loc[100, "seasonal_naive"] == 100 - k


@pytest.mark.parametrize("h", [7, 14, 30])
def test_trailing_mean(h):
    frame = build_baselines(make_series(), h)

    expected = np.arange(
        100 - h - 27, 100 - h + 1
    ).mean()

    assert frame.loc[
        100, "trailing_mean_28"
    ] == pytest.approx(expected)


@pytest.mark.parametrize("h", [7, 14, 30])
def test_same_weekday_mean(h):
    frame = build_baselines(make_series(), h)

    k = 7 * ((h + 6) // 7)

    expected = np.mean([
        100 - k - 7 * i for i in range(4)
    ])

    assert frame.loc[
        100, "same_dow_mean_4w"
    ] == pytest.approx(expected)


@pytest.mark.parametrize("h", [7, 14, 30])
def test_no_future_leakage(h):
    original = make_series()
    changed = original.copy()

    changed.loc[
        100 - h + 1:, "Units_Sold"
    ] += 100000

    a = build_baselines(original, h)
    b = build_baselines(changed, h)

    pd.testing.assert_series_equal(
        a.loc[100, BASELINE_NAMES],
        b.loc[100, BASELINE_NAMES],
        check_exact=True,
    )


def test_series_isolation():
    a = make_series()

    b = a.copy()
    b["Product_ID"] = "P2"
    b["Units_Sold"] += 1000

    frame = build_baselines(
        pd.concat([a, b], ignore_index=True), 7
    )

    first = frame.loc[
        frame["Product_ID"].eq("P2")
    ].iloc[0]

    assert first[BASELINE_NAMES].isna().all()


def test_unsorted_input():
    df = make_series()

    a = build_baselines(df, 30)

    b = build_baselines(
        df.sample(frac=1, random_state=42), 30
    )

    pd.testing.assert_frame_equal(a, b)


def test_duplicate_keys():
    df = make_series()

    with pytest.raises(ValueError):
        build_baselines(
            pd.concat([df, df.iloc[:1]]), 7
        )


def test_date_gap():
    df = make_series().drop(index=50)

    with pytest.raises(ValueError):
        build_baselines(df, 7)
