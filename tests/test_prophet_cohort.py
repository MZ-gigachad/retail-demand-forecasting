import pandas as pd
import pytest

from src.datasets.prophet_cohort import (
    build_cohort,
    build_levels,
)


@pytest.fixture
def cohort_data():
    dates = pd.date_range(
        "2024-01-01", "2024-05-30"
    )

    rows = []

    for product, launch, units in [
        ("P1", "2024-01-01", 2),
        ("P2", "2024-01-15", 3),
        ("P3", "2024-04-15", 5),
    ]:
        for date in dates:
            if date < pd.Timestamp(launch):
                continue

            rows.append({
                "Date": date,
                "Store_ID": "S1",
                "Product_ID": product,
                "Category": "Food",
                "Units_Sold": units,
                "Units_Sold_Raw": units,
                "Promotion": 0,
                "Price": 10.0,
                "Regular_Price": 10.0,
            })

    split = {
        "train_end": "2024-04-30",
        "val_start": "2024-05-01",
        "val_end": "2024-05-30",
    }

    return pd.DataFrame(rows), split


def test_mature_series_selection(cohort_data):
    clean, split = cohort_data

    cohort = build_cohort(
        clean, split["val_start"], 90
    )

    assert set(cohort["Product_ID"]) == {"P1", "P2"}


def test_cohort_ignores_future_launches(cohort_data):
    clean, split = cohort_data

    original = build_cohort(
        clean, split["val_start"], 90
    )

    extra = clean.iloc[-1:].copy()
    extra["Product_ID"] = "P4"
    extra["Date"] = pd.Timestamp("2024-05-15")

    changed = build_cohort(
        pd.concat([clean, extra], ignore_index=True),
        split["val_start"],
        90,
    )

    pd.testing.assert_frame_equal(original, changed)


def test_fixed_population(cohort_data):
    clean, split = cohort_data

    cohort = build_cohort(
        clean, split["val_start"], 90
    )

    levels = build_levels(clean, cohort, split)

    total = levels.loc[
        levels["level"].eq("total")
        & levels["split"].eq("val")
    ]

    assert len(total) == 30
    assert total["n_active"].eq(2).all()
    assert total["y_raw"].eq(5).all()


def test_hierarchy_reconciliation(cohort_data):
    clean, split = cohort_data

    cohort = build_cohort(
        clean, split["val_start"], 90
    )

    levels = build_levels(clean, cohort, split)

    totals = levels.loc[
        levels["split"].eq("val")
    ].groupby("level")["y_raw"].sum()

    assert totals.eq(150).all()


def test_future_data_rejected(cohort_data):
    clean, split = cohort_data

    cohort = build_cohort(
        clean, split["val_start"], 90
    )

    extra = clean.iloc[-1:].copy()
    extra["Date"] = pd.Timestamp("2024-06-01")

    with pytest.raises(ValueError, match="beyond validation"):
        build_levels(
            pd.concat([clean, extra], ignore_index=True),
            cohort,
            split,
        )


def test_duplicate_rows_rejected(cohort_data):
    clean, split = cohort_data

    cohort = build_cohort(
        clean, split["val_start"], 90
    )

    with pytest.raises(ValueError, match="Duplicate"):
        build_levels(
            pd.concat([clean, clean.iloc[:1]], ignore_index=True),
            cohort,
            split,
        )


def test_invalid_price_rejected(cohort_data):
    clean, split = cohort_data

    cohort = build_cohort(
        clean, split["val_start"], 90
    )

    clean.loc[0, "Regular_Price"] = 0

    with pytest.raises(ValueError, match="Invalid price"):
        build_levels(clean, cohort, split)
