
"""Small deterministic leakage regression tests."""

import numpy as np
import pandas as pd
import pytest

from scripts.check_provenance import independent_scalers
from src.datasets.scalers import fit_series_scalers
from src.evaluation.baselines import build_baselines


@pytest.fixture
def tiny_sales():

    dates = pd.date_range(
        "2020-01-01", periods=400
    )

    rows = []

    for store in range(2):

        for product in range(3):

            for i, date in enumerate(dates):

                rows.append({
                    "Date": date,
                    "Store_ID": f"S{store}",
                    "Product_ID": f"P{product}",
                    "Category": "Synthetic",
                    "Units_Sold": (
                        5 + product + i % 7
                    ),
                    "Promotion": int(i % 30 == 0),
                    "Holiday": int(i % 90 == 0),
                })

    return pd.DataFrame(rows)


def test_independent_scaler_provenance(tiny_sales):

    cutoff = pd.Timestamp("2020-10-01")

    train = tiny_sales.loc[
        tiny_sales["Date"].le(cutoff)
    ]

    expected = independent_scalers(train)

    actual = fit_series_scalers(train)

    pd.testing.assert_frame_equal(
        expected[actual.columns],
        actual,
        check_dtype=False,
        check_exact=False,
        atol=1e-8,
        rtol=1e-8,
    )


@pytest.mark.parametrize("horizon", [7, 14, 30])
def test_future_target_perturbation(tiny_sales, horizon):

    changed = tiny_sales.copy()

    d = pd.Timestamp("2020-10-01")

    changed.loc[
        changed["Date"].eq(d),
        "Units_Sold",
    ] += 10000

    a = build_baselines(tiny_sales, horizon)
    b = build_baselines(changed, horizon)

    protected = d + pd.Timedelta(days=horizon - 1)

    columns = [
        "seasonal_naive",
        "trailing_mean_28",
        "same_dow_mean_4w",
    ]

    pd.testing.assert_frame_equal(
        a.loc[a["Date"].le(protected), columns],
        b.loc[b["Date"].le(protected), columns],
        check_exact=True,
    )


def test_deliberate_future_leak_detected(tiny_sales):

    changed = tiny_sales.copy()

    d = pd.Timestamp("2020-10-01")

    changed.loc[
        changed["Date"].eq(d),
        "Units_Sold",
    ] += 10000

    def leaky(frame):

        values = frame.groupby(
            ["Store_ID", "Product_ID"]
        )["Units_Sold"].shift(-1)

        return values.loc[
            frame["Date"].lt(d)
        ]

    with pytest.raises(AssertionError):

        pd.testing.assert_series_equal(
            leaky(tiny_sales),
            leaky(changed),
        )


def test_scaler_future_poisoning(tiny_sales):

    cutoff = pd.Timestamp("2020-10-01")

    changed = tiny_sales.copy()

    changed.loc[
        changed["Date"].gt(cutoff),
        "Units_Sold",
    ] += 10000

    a = fit_series_scalers(
        tiny_sales.loc[
            tiny_sales["Date"].le(cutoff)
        ]
    )

    b = fit_series_scalers(
        changed.loc[
            changed["Date"].le(cutoff)
        ]
    )

    pd.testing.assert_frame_equal(
        a, b, check_exact=True
    )
