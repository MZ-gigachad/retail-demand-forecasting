"""Finalize Prophet development series and holiday calendar."""

import json

import numpy as np
import pandas as pd

from src.config import CFG, PROCESSED_DIR, REPORTS_DIR
from src.evaluation.backtest import (
    KEY,
    SERIES,
    normalize_keys,
)
from src.evaluation.baselines import BASELINE_NAMES
from src.evaluation.metrics import report


def select_eligible_series(original, eligible, size=40):
    """Preserve eligible original selections and replace others."""
    original = normalize_keys(original, SERIES)
    eligible = normalize_keys(eligible, SERIES)

    if len(eligible) < size:
        raise ValueError("Insufficient eligible series")

    retained = original[SERIES].merge(
        eligible,
        on=SERIES,
        how="inner",
        validate="one_to_one",
    )

    if len(retained) > size:
        raise ValueError("Too many original selections")

    selected = retained.copy()

    removed = original.merge(
        eligible[SERIES],
        on=SERIES,
        how="left",
        indicator=True,
    )

    removed = removed.loc[
        removed["_merge"].eq("left_only")
    ]

    for _, old in removed.iterrows():
        if len(selected) >= size:
            break

        available = eligible.merge(
            selected[SERIES],
            on=SERIES,
            how="left",
            indicator=True,
        )

        available = available.loc[
            available["_merge"].eq("left_only")
        ].drop(columns="_merge")

        same = available.loc[
            available["demand_class"].eq(old["demand_class"])
            & available["abc_class"].eq(old["abc_class"])
        ]

        if same.empty:
            same = available.loc[
                available["demand_class"].eq(old["demand_class"])
            ]

        if same.empty:
            same = available

        replacement = same.sort_values(SERIES).head(1)

        selected = pd.concat(
            [selected, replacement],
            ignore_index=True,
        )

    if len(selected) < size:
        available = eligible.merge(
            selected[SERIES],
            on=SERIES,
            how="left",
            indicator=True,
        )

        available = available.loc[
            available["_merge"].eq("left_only")
        ].drop(columns="_merge")

        selected = pd.concat(
            [
                selected,
                available.sort_values(SERIES).head(
                    size - len(selected)
                ),
            ],
            ignore_index=True,
        )

    selected = normalize_keys(selected, SERIES)

    assert len(selected) == size

    return selected.sort_values(SERIES).reset_index(drop=True)


def normalize_holidays(holidays):
    """Normalize clear aliases without changing calendar dates."""
    result = holidays.copy()

    result["ds"] = pd.to_datetime(result["ds"])

    aliases = {
        "bakrid": "Eid al-Adha",
        "eid al-adha": "Eid al-Adha",
        "eid-ul-adha": "Eid al-Adha",
        "eid ul-adha": "Eid al-Adha",
        "gandhi jayanti": "Gandhi Jayanti",
        "mahatma gandhi jayanti": "Gandhi Jayanti",
        "gandhi's birthday": "Gandhi Jayanti",
        "mahatma gandhi's birthday": "Gandhi Jayanti",
    }

    result["holiday"] = result["holiday"].map(
        lambda name: aliases.get(
            str(name).strip().casefold(),
            str(name).strip(),
        )
    )

    if result[["ds", "holiday"]].isna().any().any():
        raise ValueError("Invalid holiday records")

    result = result.drop_duplicates()

    if result.duplicated(["ds", "holiday"]).any():
        raise ValueError("Conflicting holiday windows")

    return result.sort_values(
        ["ds", "holiday"]
    ).reset_index(drop=True)


def main():
    root = PROCESSED_DIR
    output = root / "prophet"

    split = CFG["split"]

    start = pd.Timestamp(split["val_start"])
    end = pd.Timestamp(split["val_end"])
    cutoff = pd.Timestamp(split["train_end"])

    cohort = pd.read_parquet(
        output / "cohort_series.parquet"
    )

    classes = pd.read_parquet(
        output / "training_series_classes.parquet"
    )

    original = pd.read_parquet(
        output / "selected_series_metadata.parquet"
    )

    index = pd.read_parquet(
        root / "eval_index_rolling_val_candidate.parquet"
    )

    index = normalize_keys(index)

    assert index["split"].eq("val").all()

    counts = index.groupby(
        SERIES, observed=True
    )["Date"].nunique().reset_index(name="val_days")

    eligible = cohort.merge(
        classes,
        on=SERIES,
        validate="one_to_one",
    ).merge(
        counts,
        on=SERIES,
        validate="one_to_one",
    )

    eligible = eligible.loc[
        eligible["val_days"].eq(120)
        & eligible["n_train"].ge(365)
        & eligible["nonzero_days"].ge(2)
    ].copy()

    selected = select_eligible_series(
        original, eligible, size=40
    )

    retained = original[SERIES].merge(
        selected[SERIES],
        on=SERIES,
    )

    print("\n===== SELECTED SERIES =====")
    print(f"Eligible series: {len(eligible):,}")
    print(f"Selected series: {len(selected)}")
    print(f"Original selections retained: {len(retained)}")
    print(f"Replacements: {40 - len(retained)}")

    print("\nDemand and ABC distribution:")

    print(
        pd.crosstab(
            selected["demand_class"],
            selected["abc_class"],
        ).to_string()
    )

    selected_index = index.merge(
        selected[SERIES],
        on=SERIES,
        how="inner",
        validate="many_to_one",
    )

    assert len(selected_index) == 4800

    assert selected_index.groupby(
        SERIES
    )["Date"].nunique().eq(120).all()

    assert selected_index.groupby(
        SERIES + ["block"]
    ).size().eq(30).all()

    print("[PASS] All 40 series cover 120 validation days")
    print("[PASS] All 160 series-blocks are complete")

    clean = pd.read_parquet(
        root / "clean_sales.parquet",
        columns=KEY + [
            "Category",
            "Units_Sold",
            "Units_Sold_Raw",
            "Promotion",
            "Price",
            "Regular_Price",
        ],
        filters=[("Date", "<=", end)],
    )

    clean = normalize_keys(clean)

    data = clean.merge(
        selected[SERIES],
        on=SERIES,
        validate="many_to_one",
    )

    assert data["Date"].max() == end

    assert data["Regular_Price"].gt(0).all()

    data["unique_id"] = (
        data["Store_ID"].astype(str)
        + "|"
        + data["Product_ID"].astype(str)
    )

    data["level"] = "series"
    data["price_ratio"] = data["Price"] / data["Regular_Price"]
    data["promotion"] = data["Promotion"]
    data["n_active"] = 1

    data["split"] = np.where(
        data["Date"].le(cutoff),
        "train",
        "val",
    )

    data = data.rename(columns={
        "Date": "ds",
        "Units_Sold": "y",
        "Units_Sold_Raw": "y_raw",
    })

    data = data[
        [
            "unique_id", "level", "ds",
            "y", "y_raw", "promotion",
            "price_ratio", "n_active", "split",
            "Store_ID", "Product_ID", "Category",
        ]
    ].sort_values(
        ["unique_id", "ds"]
    ).reset_index(drop=True)

    assert data["unique_id"].nunique() == 40

    assert not data.duplicated(
        ["unique_id", "ds"]
    ).any()

    gaps = data.groupby(
        "unique_id"
    )["ds"].diff().dropna()

    assert gaps.eq(pd.Timedelta(days=1)).all()

    values = data[
        ["y", "y_raw", "promotion", "price_ratio"]
    ].to_numpy(dtype="float64")

    assert np.isfinite(values).all()
    assert (values >= 0).all()

    assert len(data.loc[
        data["split"].eq("val")
    ]) == 4800

    print("[PASS] Selected Prophet dataset validated")

    holidays = pd.read_parquet(
        output / "holidays.parquet"
    )

    assert holidays[["ds", "holiday"]].notna().all().all()

    normalized = normalize_holidays(holidays)

    assert set(pd.to_datetime(holidays["ds"])) == set(
        normalized["ds"]
    )

    print("\n===== HOLIDAY NORMALIZATION =====")
    print(f"Original records: {len(holidays)}")
    print(f"Normalized records: {len(normalized)}")
    print(f"Original labels: {holidays['holiday'].nunique()}")
    print(f"Normalized labels: {normalized['holiday'].nunique()}")

    print(
        normalized.groupby("holiday").size().to_string()
    )

    print("[PASS] Holiday dates preserved")

    records = []

    for name in BASELINE_NAMES:
        forecasts = pd.read_parquet(
            root / "forecasts/baselines"
            / f"{name}_val.parquet"
        )

        forecasts = normalize_keys(forecasts)

        assert forecasts["split"].eq("val").all()

        scored = selected_index[KEY].merge(
            forecasts,
            on=KEY,
            how="left",
            validate="one_to_one",
        )

        assert len(scored) == 4800
        assert scored["pred"].notna().all()

        assert scored["forecast_origin"].eq(
            scored["origin"]
        ).all()

        metrics = report(
            scored, y="y_raw", p="pred"
        )

        records.append({
            "model": name,
            "population": "prophet_selected_40",
            "split": "val",
            **metrics,
        })

    benchmarks = pd.DataFrame(records)

    display = benchmarks.copy()
    display["WMAPE_pct"] = display["WMAPE"] * 100

    print("\n===== SELECTED SERIES BASELINES =====")

    print(
        display.sort_values("WMAPE")[
            ["model", "WMAPE_pct", "MAE", "RMSE", "n"]
        ].to_string(index=False)
    )

    selected.to_csv(
        output / "selected_series.csv",
        index=False,
    )

    selected_index.to_parquet(
        output / "eval_index_selected_rolling_val.parquet",
        index=False,
        compression="zstd",
    )

    data.to_parquet(
        output / "series_selected_cohort.parquet",
        index=False,
        compression="zstd",
    )

    normalized.to_parquet(
        output / "holidays_normalized.parquet",
        index=False,
        compression="zstd",
    )

    benchmarks.to_csv(
        REPORTS_DIR / "prophet_selected_baselines.csv",
        index=False,
    )

    manifest_path = output / "cohort_manifest.json"

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    manifest.update({
        "status": "prophet_development_data_ready",
        "selected_series": 40,
        "selected_original_retained": len(retained),
        "selected_validation_rows": 4800,
        "selected_complete_blocks": 160,
        "rolling_aggregate_basis_gap_pct": 0.0,
        "rolling_aggregate_validation_rows": 5280,
        "prophet_population_aligned": True,
        "comparison_basis_finalized": False,
        "catboost_coverage_verified": False,
        "holiday_aliases_normalized": True,
        "holiday_dates_preserved": True,
        "holiday_completeness_verified": False,
        "primary_future_regressors": [],
        "test_targets_loaded": False,
    })

    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n===== FINAL PROPHET MANIFEST =====")
    print(json.dumps(manifest, indent=2))

    print("\nALL TASK 2.4 DATA CHECKS PASSED")


if __name__ == "__main__":
    main()
