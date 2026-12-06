"""Allocate aggregate Prophet forecasts using historical sales shares."""

import json
import time

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, REPORTS_DIR
from src.evaluation.backtest import (
    attach_truth,
    load_truth,
    score,
    split_blocks,
)
from src.evaluation.tracking import log_experiment

SERIES = ["Store_ID", "Product_ID"]
GROUP = ["Store_ID", "Category"]
KEY = ["Date"] + SERIES


def calculate_shares(history, population, origin, window=28):
    if window <= 0:
        raise ValueError("Window must be positive")

    if population.duplicated(SERIES).any():
        raise ValueError("Duplicate population series")

    origin = pd.Timestamp(origin)

    recent = history.loc[
        history["Date"].gt(
            origin - pd.Timedelta(days=window)
        )
        & history["Date"].le(origin)
    ].copy()

    assert recent["Date"].le(origin).all()

    if not np.isfinite(recent["Units_Sold"]).all():
        raise ValueError("Nonfinite historical sales")

    if recent["Units_Sold"].lt(0).any():
        raise ValueError("Negative historical sales")

    totals = recent.groupby(
        SERIES, observed=True
    )["Units_Sold"].sum().reset_index(
        name="historical_units"
    )

    shares = population.merge(
        totals,
        on=SERIES,
        how="left",
        validate="one_to_one",
    )

    shares["historical_units"] = (
        shares["historical_units"].fillna(0)
    )

    denominator = shares.groupby(
        GROUP, observed=True
    )["historical_units"].transform("sum")

    group_size = shares.groupby(
        GROUP, observed=True
    )["Product_ID"].transform("size")

    shares["zero_group_fallback"] = denominator.eq(0)

    shares["share"] = (
        shares["historical_units"]
        / denominator.replace(0, np.nan)
    ).fillna(1 / group_size)

    np.testing.assert_allclose(
        shares.groupby(
            GROUP, observed=True
        )["share"].sum(),
        1.0,
        atol=1e-10,
    )

    shares["origin"] = origin
    shares["window"] = window

    return shares


def allocate_forecasts(group_forecasts, shares):
    shares = shares.copy()

    shares["unique_id"] = (
        "sc:"
        + shares["Store_ID"].astype(str)
        + "|"
        + shares["Category"].astype(str)
    )

    columns = [
        "Date", "unique_id", "pred",
        "origin", "block", "lead_time",
        "bucket", "h_model", "forecast_origin",
    ]

    parent = group_forecasts[columns].rename(
        columns={"pred": "pred_group"}
    )

    result = parent.merge(
        shares.drop(columns="origin"),
        on="unique_id",
        how="left",
        validate="many_to_many",
    )

    assert result["share"].notna().all()

    result["pred"] = (
        result["pred_group"] * result["share"]
    )

    assert np.isfinite(result["pred"]).all()
    assert result["pred"].ge(0).all()
    assert not result.duplicated(KEY).any()

    reconciled = result.groupby(
        ["Date", "unique_id"], observed=True
    )["pred"].sum().reset_index()

    checked = parent.merge(
        reconciled,
        on=["Date", "unique_id"],
        validate="one_to_one",
    )

    assert len(checked) == len(parent)

    np.testing.assert_allclose(
        checked["pred"],
        checked["pred_group"],
        rtol=1e-9,
        atol=1e-8,
    )

    result["model"] = "prophet"
    result["variant"] = (
        "top_down_" + result["window"].astype(str)
    )

    result["split"] = "val"
    result["fallback"] = 0
    result["conditional"] = False

    return result


def main():
    started = time.perf_counter()

    root = PROCESSED_DIR / "prophet"
    out = PROCESSED_DIR / "forecasts" / "prophet"

    blocks = split_blocks("val")

    cohort = pd.read_parquet(
        root / "cohort_series.parquet"
    )

    cohort = cohort[SERIES].drop_duplicates()

    assert len(cohort) == 1068

    history = pd.read_parquet(
        PROCESSED_DIR / "clean_sales.parquet",
        columns=[
            "Date", "Store_ID", "Product_ID",
            "Category", "Units_Sold",
        ],
        filters=[
            ("Date", "<=", blocks[-1]["origin"])
        ],
    )

    history["Date"] = pd.to_datetime(history["Date"])

    for col in SERIES + ["Category"]:
        history[col] = history[col].astype(str)

    for col in SERIES:
        cohort[col] = cohort[col].astype(str)

    history = history.merge(
        cohort,
        on=SERIES,
        validate="many_to_one",
    )

    population = history[
        SERIES + ["Category"]
    ].drop_duplicates()

    assert len(population) == 1068
    assert not population.duplicated(SERIES).any()

    parent = pd.read_parquet(
        out / "best_refit_val.parquet"
    )

    parent = parent.loc[
        parent["level"].eq("store_category")
    ].copy()

    assert len(parent) == 3600
    assert parent["split"].eq("val").all()

    index = pd.read_parquet(
        root / "eval_index_cohort_rolling_val.parquet"
    )

    index["Date"] = pd.to_datetime(index["Date"])

    for col in SERIES:
        index[col] = index[col].astype(str)

    assert len(index) == 128160
    assert index["split"].eq("val").all()

    truth = load_truth("val")

    all_metrics = []
    all_segments = []
    all_shares = []
    all_forecasts = []

    for window in [28, 56]:
        print("\n===== WINDOW:", window, "DAYS =====")

        parts = []

        for block in blocks:
            origin = block["origin"]

            shares = calculate_shares(
                history,
                population,
                origin,
                window,
            )

            assert len(shares) == 1068

            current = parent.loc[
                parent["block"].eq(block["block"])
            ]

            allocated = allocate_forecasts(
                current, shares
            )

            assert len(allocated) == 1068 * 30

            parts.append(allocated)
            all_shares.append(shares)

            print(
                "[PASS] Block", block["block"],
                "| rows:", len(allocated),
                "| zero-group fallback series:",
                int(shares["zero_group_fallback"].sum()),
            )

        forecast = pd.concat(
            parts, ignore_index=True
        )

        assert len(forecast) == 128160

        clean_forecast = forecast[
            KEY + [
                "pred", "forecast_origin",
                "model", "variant", "fallback",
            ]
        ].copy()

        evaluated = attach_truth(
            clean_forecast,
            truth,
            index,
        )

        assert len(evaluated) == 128160

        variant = f"top_down_{window}"

        metrics = score(
            evaluated, target="y_raw"
        )

        all_metrics.append({
            "variant": variant,
            **metrics,
        })

        for segment in [
            "demand_class",
            "abc_class",
            "lead_time",
            "bucket",
            "block",
        ]:
            for value, group in evaluated.groupby(
                segment, observed=True
            ):
                all_segments.append({
                    "variant": variant,
                    "segment": segment,
                    "value": str(value),
                    **score(group, target="y_raw"),
                })

        evaluated.to_parquet(
            out / f"{variant}_val.parquet",
            index=False,
            compression="zstd",
        )

        all_forecasts.append(evaluated)

        log_experiment(
            model="prophet",
            variant=variant,
            params={
                "share_window": window,
                "parent": "best_refit",
                "zero_group_fallback": "equal_share",
                "population": "fixed_cohort",
            },
            metrics=metrics,
            split="val",
            feature_set="historical_sales_shares",
            horizon_or_bucket="series:1-30",
            seed=42,
            notes=(
                "No additional model fitting; "
                "shares computed through each origin"
            ),
        )

        print("[PASS] Matched evaluation rows:", len(evaluated))
        print("WMAPE (%):", metrics["WMAPE"] * 100)

    for baseline in [
        "seasonal_naive",
        "trailing_mean_28",
        "same_dow_mean_4w",
    ]:
        base = pd.read_parquet(
            PROCESSED_DIR / "forecasts" / "baselines"
            / f"{baseline}_val.parquet"
        )

        base = index[KEY].merge(
            base[KEY + ["pred", "y_raw"]],
            on=KEY,
            validate="one_to_one",
        )

        assert len(base) == len(index)

        base["split"] = "val"

        all_metrics.append({
            "variant": baseline,
            **score(base, target="y_raw"),
        })

        segment_columns = [
            "demand_class", "abc_class",
            "lead_time", "bucket", "block",
        ]

        base = base.merge(
            all_forecasts[0][KEY + segment_columns],
            on=KEY,
            validate="one_to_one",
        )

        for segment in segment_columns:
            for value, group in base.groupby(
                segment, observed=True
            ):
                all_segments.append({
                    "variant": baseline,
                    "segment": segment,
                    "value": str(value),
                    **score(group, target="y_raw"),
                })

    metrics = pd.DataFrame(all_metrics)
    metrics["WMAPE_pct"] = metrics["WMAPE"] * 100

    metrics = metrics.sort_values("WMAPE")

    segments = pd.DataFrame(all_segments)

    segments["WMAPE_pct"] = segments["WMAPE"] * 100

    shares = pd.concat(
        all_shares, ignore_index=True
    )

    shares.to_parquet(
        root / "top_down_shares.parquet",
        index=False,
        compression="zstd",
    )

    metrics.to_csv(
        REPORTS_DIR / "prophet_top_down_metrics.csv",
        index=False,
    )

    segments.to_csv(
        REPORTS_DIR / "prophet_top_down_segments.csv",
        index=False,
    )

    best_top_down = metrics.loc[
        metrics["variant"].str.startswith("top_down")
    ].iloc[0]

    best_baseline = metrics.loc[
        ~metrics["variant"].str.startswith("top_down")
    ].iloc[0]

    summary = {
        "status": "top_down_completed",
        "population_series": 1068,
        "validation_blocks": 4,
        "windows": [28, 56],
        "rows_per_variant": 128160,
        "total_forecast_rows": 256320,
        "share_rows": len(shares),
        "best_top_down": best_top_down["variant"],
        "best_top_down_WMAPE_pct": float(
            best_top_down["WMAPE_pct"]
        ),
        "best_baseline": best_baseline["variant"],
        "best_baseline_WMAPE_pct": float(
            best_baseline["WMAPE_pct"]
        ),
        "skill_pct": float(
            100 * (
                1 - best_top_down["WMAPE"]
                / best_baseline["WMAPE"]
            )
        ),
        "excluded_noncohort_eval_rows": 510,
        "reconciliation_passed": True,
        "matched_evaluation_rows": True,
        "additional_model_fits": 0,
        "test_targets_loaded": False,
        "intervals_provided": False,
        "wall_seconds": time.perf_counter() - started,
    }

    (
        REPORTS_DIR / "prophet_top_down_summary.json"
    ).write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n===== OVERALL COMPARISON =====")

    print(metrics[
        ["variant", "WMAPE_pct", "MAE", "RMSE", "Bias"]
    ].round(4).to_string(index=False))

    print("\n===== DEMAND CLASS COMPARISON =====")

    print(
        segments.loc[
            segments["segment"].eq("demand_class")
        ].pivot(
            index="value",
            columns="variant",
            values="WMAPE_pct",
        ).round(4).to_string()
    )

    print("\n===== ABC CLASS COMPARISON =====")

    print(
        segments.loc[
            segments["segment"].eq("abc_class")
        ].pivot(
            index="value",
            columns="variant",
            values="WMAPE_pct",
        ).round(4).to_string()
    )

    print("\n===== FINAL SUMMARY =====")
    print(json.dumps(summary, indent=2))

    print("ALL TOP-DOWN CHECKS PASSED")


if __name__ == "__main__":
    main()
