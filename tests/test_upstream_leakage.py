"""Regression tests for upstream data leakage prevention."""

import numpy as np
import pandas as pd
import pytest

from src.config import EXTERNAL_DIR
from src.data.inventory import simulate_series
from src.data.build_masters import build_store_master


INVENTORY_PARAMS = {
    "lead_time": 7,
    "moq": 5,
    "seed": 42,
    "review": 7,
    "z": 1.65,
    "window": 28,
    "cover": 14,
}


@pytest.mark.parametrize(
    "day", [1, 3, 6, 10, 13, 28, 60, 119]
)
def test_inventory_future_demand_invariance(day):
    sales = np.full(120, 4.0)

    modified = sales.copy()
    modified[day] += 1000

    inv_a, short_a = simulate_series(
        sales, **INVENTORY_PARAMS
    )

    inv_b, short_b = simulate_series(
        modified, **INVENTORY_PARAMS
    )

    np.testing.assert_array_equal(
        inv_a[:day], inv_b[:day]
    )

    np.testing.assert_array_equal(
        short_a[:day], short_b[:day]
    )


@pytest.mark.parametrize(
    "length", [1, 3, 7, 14, 28, 60, 119]
)
def test_inventory_truncated_history(length):
    sales = np.full(120, 4.0)

    inv_a, short_a = simulate_series(
        sales, **INVENTORY_PARAMS
    )

    inv_b, short_b = simulate_series(
        sales[:length], **INVENTORY_PARAMS
    )

    np.testing.assert_array_equal(
        inv_a[:length], inv_b
    )

    np.testing.assert_array_equal(
        short_a[:length], short_b
    )


def test_inventory_opening_stock():
    sales = np.full(30, 4.0)

    inv, short = simulate_series(
        sales, **INVENTORY_PARAMS
    )

    assert inv[0] == 3.0
    assert short[0] == 0.0


@pytest.fixture
def store_sales():
    mapping = pd.read_csv(
        EXTERNAL_DIR / "store_mapping.csv"
    )

    rows = []

    for i, store in enumerate(
        mapping["Source_Store_ID"]
    ):
        for day in range(30):
            rows.append({
                "store_id": store,
                "Date": pd.Timestamp("2025-01-01")
                        + pd.Timedelta(days=day),
                "Units_Sold": (i + 1) * 10,
            })

    return pd.DataFrame(rows)


def test_store_master_future_sales_invariance(store_sales):
    baseline = build_store_master(store_sales)

    for store in store_sales["store_id"].unique():
        modified = store_sales.copy()

        mask = (
            modified["store_id"].eq(store)
            & modified["Date"].gt("2025-01-15")
        )

        modified.loc[mask, "Units_Sold"] += 10000

        pd.testing.assert_frame_equal(
            baseline,
            build_store_master(modified),
        )


def test_store_master_truncated_history(store_sales):
    truncated = store_sales.loc[
        store_sales["Date"].le("2025-01-15")
    ]

    pd.testing.assert_frame_equal(
        build_store_master(store_sales),
        build_store_master(truncated),
    )


def test_store_master_row_order(store_sales):
    pd.testing.assert_frame_equal(
        build_store_master(store_sales),
        build_store_master(
            store_sales.sample(frac=1, random_state=42)
        ),
    )


def test_store_master_target_independence(store_sales):
    pd.testing.assert_frame_equal(
        build_store_master(store_sales),
        build_store_master(
            store_sales.drop(columns=["Units_Sold"])
        ),
    )


def test_store_master_fixed_catalogue(store_sales):
    partial = store_sales.loc[
        store_sales["store_id"].eq(
            store_sales["store_id"].iloc[0]
        )
    ]

    pd.testing.assert_frame_equal(
        build_store_master(store_sales),
        build_store_master(partial),
    )


def test_store_master_unknown_store(store_sales):
    invalid = store_sales.copy()
    invalid.loc[0, "store_id"] = "UNKNOWN_STORE"

    with pytest.raises(
        ValueError, match="Unmapped source stores"
    ):
        build_store_master(invalid)
