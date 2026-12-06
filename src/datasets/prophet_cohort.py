"""Build fixed-cohort Prophet development datasets."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CFG, PROCESSED_DIR

SERIES = ["Store_ID", "Product_ID"]

LEVEL_COLUMNS = [
    "unique_id",
    "level",
    "ds",
    "y",
    "y_raw",
    "promotion",
    "price_ratio",
    "n_active",
    "split",
]

LEVEL_SPECS = {
    "total": ([], "total"),
    "category": (["Category"], "cat:"),
    "store": (["Store_ID"], "store:"),
    "store_category": (
        ["Store_ID", "Category"], "sc:"
    ),
}


def build_cohort(clean, val_start, min_history=90):
    """Select mature series using pre-validation launch dates."""
    start = pd.Timestamp(val_start)

    history = clean.loc[
        clean["Date"].lt(start)
    ]

    launch = history.groupby(
        SERIES, observed=True
    )["Date"].min().reset_index(name="launch")

    cutoff = start - pd.Timedelta(
        days=min_history
    )

    cohort = launch.loc[
        launch["launch"].le(cutoff)
    ].copy()

    if cohort.empty:
        raise ValueError("No eligible cohort series")

    return cohort.sort_values(
        SERIES
    ).reset_index(drop=True)


def build_levels(clean, cohort, split_cfg):
    """Aggregate a fixed series population through validation."""
    clean = clean.copy()

    clean["Date"] = pd.to_datetime(
        clean["Date"]
    ).astype("datetime64[ns]")

    end = pd.Timestamp(split_cfg["val_end"])
    train_end = pd.Timestamp(split_cfg["train_end"])
    val_start = pd.Timestamp(split_cfg["val_start"])

    if clean["Date"].gt(end).any():
        raise ValueError("Development data extends beyond validation")

    if clean.duplicated(["Date"] + SERIES).any():
        raise ValueError("Duplicate daily series rows")

    if cohort.duplicated(SERIES).any():
        raise ValueError("Duplicate cohort series")

    data = clean.merge(
        cohort[SERIES],
        on=SERIES,
        how="inner",
        validate="many_to_one",
    )

    if data.empty:
        raise ValueError("Empty cohort dataset")

    if data[["Date"] + SERIES + ["Category"]].isna().any().any():
        raise ValueError("Missing grouping keys")

    for col in ("Units_Sold", "Units_Sold_Raw"):
        values = data[col].to_numpy(dtype="float64")

        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid target: {col}")

    for col in ("Price", "Regular_Price"):
        values = data[col].to_numpy(dtype="float64")

        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"Invalid price: {col}")

    data["price_ratio"] = (
        data["Price"] / data["Regular_Price"]
    )

    if not data["Promotion"].isin([0, 1]).all():
        raise ValueError("Invalid promotion indicator")

    output = []

    for level, (groups, prefix) in LEVEL_SPECS.items():
        frame = data.groupby(
            ["Date"] + groups,
            observed=True,
        ).agg(
            y=("Units_Sold", "sum"),
            y_raw=("Units_Sold_Raw", "sum"),
            promotion=("Promotion", "mean"),
            price_ratio=("price_ratio", "mean"),
            n_active=("Product_ID", "size"),
        ).reset_index()

        frame["level"] = level

        if groups:
            frame["unique_id"] = (
                prefix
                + frame[groups].astype(str).agg(
                    "|".join, axis=1
                )
            )
        else:
            frame["unique_id"] = "total"

        frame = frame.rename(
            columns={"Date": "ds"}
        )

        frame["split"] = np.select(
            [
                frame["ds"].le(train_end),
                frame["ds"].between(val_start, end),
            ],
            ["train", "val"],
            default="excluded",
        )

        output.append(frame[LEVEL_COLUMNS])

    result = pd.concat(
        output, ignore_index=True
    ).sort_values(
        ["level", "unique_id", "ds"]
    ).reset_index(drop=True)

    validate_levels(result, len(cohort))

    return result


def validate_levels(levels, cohort_size):
    """Check daily continuity and exact hierarchy reconciliation."""
    if levels.duplicated(["unique_id", "ds"]).any():
        raise ValueError("Duplicate aggregate keys")

    ordered = levels.sort_values(
        ["unique_id", "ds"]
    )

    gaps = ordered.groupby(
        "unique_id"
    )["ds"].diff().dropna()

    if not gaps.eq(pd.Timedelta(days=1)).all():
        raise ValueError("Aggregate dates contain gaps")

    values = levels[
        ["y", "y_raw", "promotion", "price_ratio", "n_active"]
    ].to_numpy(dtype="float64")

    if not np.isfinite(values).all():
        raise ValueError("Non-finite aggregate values")

    if (levels[["y", "y_raw"]] < 0).any().any():
        raise ValueError("Negative aggregate targets")

    if not levels["promotion"].between(0, 1).all():
        raise ValueError("Invalid aggregate promotion")

    if not levels["price_ratio"].gt(0).all():
        raise ValueError("Invalid aggregate price ratio")

    if not levels["n_active"].gt(0).all():
        raise ValueError("Invalid active series count")

    total = levels.loc[
        levels["level"].eq("total")
    ].set_index("ds").sort_index()

    for level in ("category", "store", "store_category"):
        summed = levels.loc[
            levels["level"].eq(level)
        ].groupby("ds")[
            ["y", "y_raw", "n_active"]
        ].sum()

        pd.testing.assert_index_equal(
            summed.index, total.index
        )

        np.testing.assert_allclose(
            summed.to_numpy(),
            total[["y", "y_raw", "n_active"]].to_numpy(),
            rtol=0,
            atol=1e-6,
        )

    validation = total.loc[
        total["split"].eq("val")
    ]

    if validation.empty:
        raise ValueError("No validation dates")

    if not validation["n_active"].eq(cohort_size).all():
        raise ValueError("Validation cohort population changed")


def main():
    root = Path(PROCESSED_DIR)
    output = root / "prophet"

    split = CFG["split"]
    val_start = pd.Timestamp(split["val_start"])
    val_end = pd.Timestamp(split["val_end"])
    min_history = int(split["min_history_for_eval"])

    columns = ["Date"] + SERIES + [
        "Category",
        "Units_Sold",
        "Units_Sold_Raw",
        "Promotion",
        "Price",
        "Regular_Price",
    ]

    clean = pd.read_parquet(
        root / "clean_sales.parquet",
        columns=columns,
        filters=[("Date", "<=", val_end)],
    )

    clean["Date"] = pd.to_datetime(
        clean["Date"]
    ).astype("datetime64[ns]")

    cohort = build_cohort(
        clean, val_start, min_history
    )

    levels = build_levels(
        clean, cohort, split
    )

    validation = clean.loc[
        clean["Date"].between(val_start, val_end)
    ]

    cohort_val = validation.merge(
        cohort[SERIES],
        on=SERIES,
        validate="many_to_one",
    )

    all_units = float(
        validation["Units_Sold_Raw"].sum()
    )

    cohort_units = float(
        cohort_val["Units_Sold_Raw"].sum()
    )

    share = (
        cohort_units / all_units
        if all_units > 0 else None
    )

    counts = levels.groupby(
        "level"
    )["unique_id"].nunique()

    assert counts.to_dict() == {
        "total": 1,
        "category": 3,
        "store": 10,
        "store_category": 30,
    }

    assert len(cohort) == 1068

    validation_levels = levels.loc[
        levels["split"].eq("val")
    ]

    assert len(validation_levels) == 44 * 120

    assert validation_levels.groupby(
        "unique_id"
    )["ds"].nunique().eq(120).all()

    assert levels["ds"].max() == val_end

    print("\n===== FIXED COHORT SUMMARY =====")

    print(f"Cohort series: {len(cohort):,}")
    print(f"Validation rows: {len(cohort_val):,}")
    print(f"Validation raw units: {cohort_units:,.0f}")
    print(f"Retained unit share: {share:.4%}")

    print("\n===== AGGREGATE LEVEL COUNTS =====")
    print(counts.to_string())

    print("\n===== VALIDATION ACTIVE SERIES =====")

    activity = validation_levels.groupby(
        ["level", "unique_id"]
    )["n_active"].agg(["min", "max"])

    print(activity.to_string())

    assert activity["min"].eq(activity["max"]).all()

    print("[PASS] Fixed population across validation")
    print("[PASS] All 44 aggregate levels")
    print("[PASS] Exact hierarchy reconciliation")
    print("[PASS] Continuous daily dates")
    print("[PASS] Finite nonnegative targets")

    levels.to_parquet(
        output / "levels_cohort.parquet",
        index=False,
        compression="zstd",
    )

    cohort.to_parquet(
        output / "cohort_series.parquet",
        index=False,
        compression="zstd",
    )

    cohort.to_csv(
        output / "cohort_series.csv",
        index=False,
    )

    summary = {
        "status": "development_cohort_prepared",
        "cohort_series": len(cohort),
        "minimum_history_days": min_history,
        "launch_cutoff": str(
            (val_start - pd.Timedelta(
                days=min_history
            )).date()
        ),
        "aggregate_levels": int(counts.sum()),
        "aggregate_rows": len(levels),
        "validation_aggregate_rows": len(validation_levels),
        "validation_cohort_rows": len(cohort_val),
        "validation_raw_units": cohort_units,
        "validation_unit_share": share,
        "split_counts": {
            str(k): int(v)
            for k, v in levels.groupby("split").size().items()
        },
        "last_date": str(val_end.date()),
        "business_levels_preserved": True,
        "planned_regressors_verified": False,
        "comparison_basis_finalized": False,
        "test_targets_loaded": False,
    }

    (output / "cohort_manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n===== COHORT MANIFEST =====")
    print(json.dumps(summary, indent=2))

    print("\n===== GENERATED FILES =====")

    for name in (
        "levels_cohort.parquet",
        "cohort_series.parquet",
        "cohort_series.csv",
        "cohort_manifest.json",
    ):
        path = output / name

        print(
            f"{path}: "
            f"{path.stat().st_size / 1024**2:.3f} MB"
        )

    print("\nALL TASK 2.2 DATA CHECKS PASSED")


if __name__ == "__main__":
    main()
