
"""Generate Prophet hierarchy and selected-series datasets."""

import json
import time

import numpy as np
import pandas as pd

from src.config import CFG, PROCESSED_DIR
from src.datasets.split import assign_split
from src.features.holiday_features import extended_calendar

KEYS = ["Store_ID", "Product_ID"]


def classify_training_series(train):

    t = train[
        KEYS + ["Category", "Units_Sold", "Revenue"]
    ].copy()

    t["positive"] = t["Units_Sold"].gt(0)

    stats = (
        t.groupby(KEYS, observed=True)
        .agg(
            Category=("Category", "first"),
            n_train=("Units_Sold", "size"),
            nonzero_days=("positive", "sum"),
            revenue=("Revenue", "sum"),
        )
        .reset_index()
    )

    positive = (
        t.loc[t["positive"]]
        .groupby(KEYS, observed=True)["Units_Sold"]
        .agg(mean_positive="mean", std_positive="std")
        .reset_index()
    )

    stats = stats.merge(
        positive,
        on=KEYS,
        how="left",
        validate="one_to_one",
    )

    stats["ADI"] = (
        stats["n_train"]
        / stats["nonzero_days"].replace(0, np.nan)
    ).fillna(np.inf)

    stats["CV2"] = (
        stats["std_positive"].fillna(0)
        / stats["mean_positive"].replace(0, np.nan)
    ).pow(2).fillna(0)

    stats["demand_class"] = np.select(
        [
            stats["nonzero_days"].eq(0),
            stats["ADI"].lt(1.32) & stats["CV2"].lt(0.49),
            stats["ADI"].lt(1.32) & stats["CV2"].ge(0.49),
            stats["ADI"].ge(1.32) & stats["CV2"].lt(0.49),
        ],
        [
            "zero",
            "smooth",
            "erratic",
            "intermittent",
        ],
        default="lumpy",
    )

    stats = stats.sort_values(
        ["revenue"] + KEYS,
        ascending=[False, True, True],
    ).reset_index(drop=True)

    total = stats["revenue"].sum()

    if total <= 0:
        raise ValueError("Invalid training revenue")

    previous_share = (
        stats["revenue"].cumsum()
        - stats["revenue"]
    ) / total

    stats["abc_class"] = np.select(
        [
            previous_share.lt(0.80),
            previous_share.lt(0.95),
        ],
        ["A", "B"],
        default="C",
    )

    return stats


def select_series(stats, n=40, seed=42):

    eligible = stats.loc[
        stats["n_train"].ge(365)
        & stats["nonzero_days"].ge(2)
    ].copy()

    if len(eligible) < n:
        raise ValueError("Insufficient eligible series")

    rng = np.random.default_rng(seed)

    eligible["random_order"] = rng.random(len(eligible))

    eligible = eligible.sort_values("random_order")

    eligible["stratum_rank"] = (
        eligible.groupby(
            ["demand_class", "abc_class"],
            observed=True,
        ).cumcount()
    )

    selected = (
        eligible.sort_values(
            ["stratum_rank", "random_order"]
        )
        .head(n)
        .drop(columns=["random_order", "stratum_rank"])
        .reset_index(drop=True)
    )

    assert len(selected) == n
    assert not selected.duplicated(KEYS).any()

    return selected


def aggregate_level(df, group_cols, level):

    result = (
        df.groupby(
            ["Date"] + group_cols,
            observed=True,
        )
        .agg(
            y=("Units_Sold", "sum"),
            y_raw=("Units_Sold_Raw", "sum"),
            promotion=("Promotion", "mean"),
            price_ratio=("price_ratio", "mean"),
            n_active=("Units_Sold", "size"),
        )
        .reset_index()
        .rename(columns={"Date": "ds"})
    )

    if level == "total":

        result["unique_id"] = "total"

    elif level == "category":

        result["unique_id"] = (
            "cat:" + result["Category"].astype(str)
        )

    elif level == "store":

        result["unique_id"] = (
            "store:" + result["Store_ID"].astype(str)
        )

    else:

        result["unique_id"] = (
            "sc:"
            + result["Store_ID"].astype(str)
            + "|"
            + result["Category"].astype(str)
        )

    result["level"] = level

    return result[
        [
            "unique_id", "level", "ds",
            "y", "y_raw", "promotion",
            "price_ratio", "n_active",
        ]
    ]


def prophet_holidays(cal):

    h = cal.loc[
        cal["Holiday"].eq(1),
        ["Date", "Holiday_Name"],
    ].rename(
        columns={
            "Date": "ds",
            "Holiday_Name": "holiday",
        }
    ).copy()

    major = h["holiday"].str.contains(
        "Diwali|Holi|Eid|Christmas|Dussehra|"
        "Pongal|Onam|Navratri|Ganesh",
        case=False,
        regex=True,
        na=False,
    )

    h["lower_window"] = np.where(major, -6, 0)
    h["upper_window"] = np.where(major, 2, 0)

    assert h["holiday"].notna().all()

    return (
        h.drop_duplicates(["holiday", "ds"])
        .sort_values(["ds", "holiday"])
        .reset_index(drop=True)
    )


def validate_series(frame):

    assert not frame.duplicated(
        ["unique_id", "ds"]
    ).any()

    assert frame[["y", "y_raw"]].notna().all().all()

    assert frame[["y", "y_raw"]].ge(0).all().all()

    assert frame["promotion"].between(0, 1).all()

    assert np.isfinite(
        frame["price_ratio"].to_numpy()
    ).all()

    assert frame["price_ratio"].gt(0).all()
    assert frame["n_active"].gt(0).all()

    ordered = frame.sort_values(
        ["unique_id", "ds"]
    )

    gaps = (
        ordered.groupby("unique_id", observed=True)["ds"]
        .diff()
        .dropna()
    )

    assert gaps.eq(pd.Timedelta(days=1)).all()


def main():

    started = time.perf_counter()

    s = CFG["split"]

    cutoff = pd.Timestamp(s["train_end"])

    root = PROCESSED_DIR / "prophet"
    root.mkdir(parents=True, exist_ok=True)

    print("=== LOAD DATA ===", flush=True)

    df = pd.read_parquet(
        PROCESSED_DIR / "clean_sales.parquet",
        columns=[
            "Date", "Store_ID", "Product_ID",
            "Category", "Units_Sold",
            "Units_Sold_Raw", "Revenue",
            "Promotion", "Price", "Regular_Price",
        ],
    )

    assert len(df) == 1669875

    df["price_ratio"] = (
        df["Price"] / df["Regular_Price"]
    ).astype("float32")

    assert np.isfinite(df["price_ratio"]).all()

    train = df.loc[df["Date"].le(cutoff)]

    print("\n=== TRAINING-ONLY SERIES CLASSIFICATION ===")

    stats = classify_training_series(train)

    selected = select_series(
        stats,
        n=40,
        seed=42,
    )

    print("Training series:", len(stats))
    print("Selected series:", len(selected))

    print(
        pd.crosstab(
            selected["demand_class"],
            selected["abc_class"],
        ).to_string()
    )

    selected.to_parquet(
        root / "selected_series_metadata.parquet",
        index=False,
        compression="zstd",
    )

    stats.to_parquet(
        root / "training_series_classes.parquet",
        index=False,
        compression="zstd",
    )

    print("PASS: Training-only stratified selection")

    print("\n=== AGGREGATE HIERARCHY ===", flush=True)

    levels = pd.concat(
        [
            aggregate_level(df, [], "total"),
            aggregate_level(df, ["Category"], "category"),
            aggregate_level(df, ["Store_ID"], "store"),
            aggregate_level(
                df,
                ["Store_ID", "Category"],
                "store_category",
            ),
        ],
        ignore_index=True,
    )

    levels["split"] = assign_split(levels["ds"], s)

    validate_series(levels)

    counts = (
        levels.groupby("level")["unique_id"]
        .nunique()
    )

    assert counts.to_dict() == {
        "total": 1,
        "category": 3,
        "store": 10,
        "store_category": 30,
    }

    expected = (
        df.groupby("Date")[
            ["Units_Sold", "Units_Sold_Raw"]
        ].sum().to_numpy()
    )

    for level in counts.index:

        actual = (
            levels.loc[levels["level"].eq(level)]
            .groupby("ds")[["y", "y_raw"]]
            .sum()
            .to_numpy()
        )

        np.testing.assert_array_equal(
            actual,
            expected,
        )

    print(counts.to_string())
    print("PASS: All 44 aggregate series")
    print("PASS: Exact hierarchy reconciliation")

    print("\n=== SELECTED INDIVIDUAL SERIES ===")

    individual = df.merge(
        selected[KEYS],
        on=KEYS,
        how="inner",
        validate="many_to_one",
    )

    individual["unique_id"] = (
        individual["Store_ID"].astype(str)
        + "|"
        + individual["Product_ID"].astype(str)
    )

    individual["level"] = "series"
    individual["n_active"] = 1

    individual = individual.rename(
        columns={
            "Date": "ds",
            "Units_Sold": "y",
            "Units_Sold_Raw": "y_raw",
            "Promotion": "promotion",
        }
    )

    individual["split"] = assign_split(
        individual["ds"], s
    )

    eval_index = pd.read_parquet(
        PROCESSED_DIR / "eval_index.parquet"
    )

    eval_keys = pd.MultiIndex.from_frame(
        eval_index[["Date"] + KEYS]
    )

    individual_keys = pd.MultiIndex.from_frame(
        individual[["ds"] + KEYS]
    )

    individual["in_eval"] = individual_keys.isin(
        eval_keys
    )

    individual = individual[
        [
            "unique_id", "level", "ds",
            "Store_ID", "Product_ID", "Category",
            "y", "y_raw", "promotion",
            "price_ratio", "n_active",
            "split", "in_eval",
        ]
    ]

    validate_series(individual)

    assert individual["unique_id"].nunique() == 40

    expected_eval = eval_index.merge(
        selected[KEYS],
        on=KEYS,
        how="inner",
        validate="many_to_one",
    )

    assert individual["in_eval"].sum() == len(
        expected_eval
    )

    print("PASS: 40 selected individual series")
    print("PASS: Common evaluation subset")

    print("\n=== HOLIDAY TABLE ===")

    cal = extended_calendar(
        df["Date"].max(),
        future_days=90,
        cap=60,
    )

    holidays = prophet_holidays(cal)

    print("Holiday events:", len(holidays))

    print("\n=== SAVE PROPHET DATASETS ===")

    outputs = {
        "levels": levels,
        "series_selected": individual,
        "holidays": holidays,
    }

    for name, table in outputs.items():

        output = root / f"{name}.parquet"

        table.to_parquet(
            output,
            index=False,
            compression="zstd",
        )

        restored = pd.read_parquet(output)

        assert len(restored) == len(table)
        assert list(restored.columns) == list(table.columns)

        print(f"PASS: {name}: {len(table):,} rows")

    manifest = {
        "fit_end": cutoff.date().isoformat(),
        "selection_seed": 42,
        "selection_training_only": True,
        "aggregate_series": 44,
        "selected_series": 40,
        "aggregate_rows": len(levels),
        "selected_rows": len(individual),
        "holiday_events": len(holidays),
        "selected_eval_rows": {
            str(k): int(v)
            for k, v in individual.loc[
                individual["in_eval"]
            ].groupby("split").size().items()
        },
        "default_external_regressors": [],
        "native_holidays": True,
        "conditional_regressors": [
            "promotion",
            "price_ratio",
            "n_active",
        ],
        "conditional_regressors_verified": False,
        "evaluation_index_finalized": False,
        "seconds": round(
            time.perf_counter() - started, 2
        ),
    }

    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\n=== PROPHET SUMMARY ===")
    print(json.dumps(manifest, indent=2))

    print("\nALL TASK 7 DATASET CHECKS PASSED")


if __name__ == "__main__":
    main()
