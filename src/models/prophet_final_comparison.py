"""Compare selected Prophet models with and without refitting."""

import json
import logging
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.config import CFG, PROCESSED_DIR, REPORTS_DIR
from src.evaluation.backtest import score, split_blocks
from src.evaluation.tracking import log_experiment
from src.models.prophet_confirmation import (
    calculate_metrics,
)
from src.models.prophet_model import ProphetForecaster


def selected_candidate(level):
    arena = "series" if level == "series" else "aggregate"
    return CFG["prophet"][arena]["candidate"]


def final_params(level, history):
    config = CFG["prophet"]
    arena = "series" if level == "series" else "aggregate"

    params = dict(config["common"])
    specific = dict(config[arena])

    specific.pop("candidate")

    minimum = specific.pop(
        "min_history_days_for_yearly", None
    )

    params.update(specific)

    if minimum is not None:
        span = (
            history["ds"].max() - history["ds"].min()
        ).days + 1

        if span < minimum:
            params["yearly_seasonality"] = False

    return params


def training_history(data, origin):
    history = data.loc[
        data["ds"].le(origin),
        ["ds", "y"],
    ].sort_values("ds").copy()

    if history.empty:
        raise ValueError("Empty training history")

    if history["ds"].max() != origin:
        raise ValueError("History does not reach origin")

    return history


def forecast_frame(model, data, blocks, fit_origin, variant):
    level = data["level"].iloc[0]
    uid = data["unique_id"].iloc[0]

    future = data.loc[
        data["ds"].between(
            blocks[0]["start"],
            blocks[-1]["end"],
        ),
        ["ds", "y", "y_raw"],
    ].sort_values("ds").copy()

    assert len(future) == 30 * len(blocks)
    assert future["ds"].is_unique
    assert future["ds"].min() > fit_origin

    expected = pd.date_range(
        blocks[0]["start"],
        blocks[-1]["end"],
    )

    assert np.array_equal(
        future["ds"].to_numpy(),
        expected.to_numpy(),
    )

    predictions = model.predict(future[["ds"]])

    result = predictions[
        ["ds", "pred", "pred_lo", "pred_hi"]
    ].merge(
        future.rename(columns={"y": "y_clean"}),
        on="ds",
        validate="one_to_one",
    ).rename(columns={"ds": "Date"})

    result["level"] = level
    result["unique_id"] = uid
    result["model"] = "prophet"
    result["actual_model"] = "prophet"
    result["variant"] = variant
    result["candidate"] = selected_candidate(level)
    result["split"] = "val"
    result["fallback"] = 0
    result["conditional"] = False
    result["forecast_origin"] = fit_origin

    result["forecast_horizon"] = (
        30 if variant == "best_refit" else 120
    )

    result["forecast_age"] = (
        result["Date"] - fit_origin
    ).dt.days

    for col in ["Store_ID", "Product_ID", "Category"]:
        if col in data.columns:
            result[col] = data[col].iloc[0]

    pieces = []

    for block in blocks:
        part = result.loc[
            result["Date"].between(
                block["start"], block["end"]
            )
        ].copy()

        assert len(part) == 30

        part["origin"] = block["origin"]
        part["block"] = block["block"]

        part["lead_time"] = (
            part["Date"] - part["origin"]
        ).dt.days

        part["bucket"] = np.select(
            [
                part["lead_time"].le(7),
                part["lead_time"].le(14),
            ],
            ["1-7", "8-14"],
            default="15-30",
        )

        part["h_model"] = np.select(
            [
                part["lead_time"].le(7),
                part["lead_time"].le(14),
            ],
            [7, 14],
            default=30,
        )

        pieces.append(part)

    return pd.concat(pieces, ignore_index=True)


def fit_one(data, blocks, holidays, variant):
    logging.getLogger("cmdstanpy").setLevel(
        logging.WARNING
    )

    logging.getLogger("prophet").setLevel(
        logging.WARNING
    )

    origin = blocks[0]["origin"]
    level = data["level"].iloc[0]

    history = training_history(data, origin)

    params = final_params(level, history)

    model = ProphetForecaster(
        params=params,
        holidays=holidays,
        regressors=[],
        variant=variant,
        seed=42,
    )

    model.fit(history, origin=origin)

    result = forecast_frame(
        model, data, blocks, origin, variant
    )

    diagnostics = {
        "variant": variant,
        "level": level,
        "unique_id": data["unique_id"].iloc[0],
        "forecast_origin": origin,
        "fit_seconds": model.fit_seconds,
        "predict_seconds": model.predict_seconds,
        "training_rows": len(history),
        "training_end": history["ds"].max(),
        "forecast_rows": len(result),
    }

    return result, diagnostics


def validate_comparison(frame, reference, train_end):
    keys = ["level", "unique_id", "Date"]

    assert frame["split"].eq("val").all()
    assert frame["fallback"].eq(0).all()

    assert not frame.duplicated(
        ["variant"] + keys
    ).any()

    assert frame["forecast_origin"].le(
        frame["origin"]
    ).all()

    assert frame["Date"].gt(
        frame["forecast_origin"]
    ).all()

    assert frame["lead_time"].between(1, 30).all()

    assert np.isfinite(
        frame[["pred", "pred_lo", "pred_hi"]]
    ).all().all()

    assert frame["pred_lo"].ge(0).all()

    assert frame["pred_lo"].le(
        frame["pred"]
    ).all()

    assert frame["pred"].le(
        frame["pred_hi"]
    ).all()

    for variant, group in frame.groupby("variant"):
        assert len(group) == len(reference)

        matched = group.merge(
            reference[keys + ["y_raw"]].rename(
                columns={"y_raw": "reference_raw"}
            ),
            on=keys,
            validate="one_to_one",
        )

        assert len(matched) == len(reference)

        np.testing.assert_allclose(
            matched["y_raw"],
            matched["reference_raw"],
        )

        if variant == "best_refit":
            assert group["forecast_origin"].eq(
                group["origin"]
            ).all()

            np.testing.assert_allclose(
                group["forecast_age"],
                group["lead_time"],
            )

        else:
            assert group["forecast_origin"].eq(
                train_end
            ).all()

            assert group["forecast_age"].between(
                1, 120
            ).all()

    refit = frame.loc[
        frame["variant"].eq("best_refit")
    ]

    norefit = frame.loc[
        frame["variant"].eq("best_norefit")
        & frame["block"].eq(0)
    ]

    first = refit.loc[
        refit["block"].eq(0)
    ].merge(
        norefit[keys + ["pred"]].rename(
            columns={"pred": "norefit_pred"}
        ),
        on=keys,
        validate="one_to_one",
    )

    assert len(first) == 2520

    np.testing.assert_allclose(
        first["pred"],
        first["norefit_pred"],
        rtol=1e-6,
        atol=1e-5,
    )

    print("[PASS] First-block point forecasts agree")


def main():
    started = time.perf_counter()

    root = PROCESSED_DIR / "prophet"
    out = PROCESSED_DIR / "forecasts" / "prophet"

    train_end = pd.Timestamp(
        CFG["split"]["train_end"]
    )

    val_end = pd.Timestamp(
        CFG["split"]["val_end"]
    )

    blocks = split_blocks("val")

    assert blocks[0]["origin"] == train_end

    data = pd.concat([
        pd.read_parquet(
            root / name,
            filters=[("ds", "<=", val_end)],
        )
        for name in [
            "levels_cohort.parquet",
            "series_selected_cohort.parquet",
        ]
    ], ignore_index=True)

    assert not data["split"].eq("test").any()

    holidays = pd.read_parquet(
        root / "holidays_normalized.parquet"
    )

    groups = [
        group.copy()
        for _, group in data.groupby(
            ["level", "unique_id"], sort=True
        )
    ]

    assert len(groups) == 84

    forecasts = []
    timings = []

    for variant in ["best_refit", "best_norefit"]:
        print("\n===== RUNNING", variant, "=====")

        if variant == "best_refit":
            jobs = [
                (group, [block])
                for block in blocks
                for group in groups
            ]
        else:
            jobs = [
                (group, blocks)
                for group in groups
            ]

        print("Model fits:", len(jobs))

        results = Parallel(
            n_jobs=2,
            backend="loky",
            verbose=10,
        )(
            delayed(fit_one)(
                group, block_list, holidays, variant
            )
            for group, block_list in jobs
        )

        current = pd.concat(
            [item[0] for item in results],
            ignore_index=True,
        )

        diagnostics = pd.DataFrame(
            [item[1] for item in results]
        )

        assert len(current) == 10080

        if variant == "best_refit":
            assert len(diagnostics) == 336
        else:
            assert len(diagnostics) == 84

        current.to_parquet(
            out / f"{variant}_val.parquet",
            index=False,
            compression="zstd",
        )

        forecasts.append(current)
        timings.append(diagnostics)

    frame = pd.concat(
        forecasts, ignore_index=True
    )

    fits = pd.concat(
        timings, ignore_index=True
    )

    assert len(frame) == 20160
    assert len(fits) == 420

    reference = pd.read_parquet(
        out / "rolling_calendar_only_val.parquet"
    )

    validate_comparison(
        frame, reference, train_end
    )

    confirmation = pd.read_parquet(
        out / "confirmation_all_val.parquet"
    )

    confirmation = confirmation.loc[
        (
            confirmation["level"].eq("series")
            & confirmation["variant"].eq(
                "regularized_grid_winner"
            )
        )
        | (
            confirmation["level"].ne("series")
            & confirmation["variant"].eq(
                "raw_grid_winner"
            )
        )
    ]

    keys = ["Date", "level", "unique_id"]

    matched = frame.loc[
        frame["variant"].eq("best_refit")
    ].merge(
        confirmation[keys + ["pred"]].rename(
            columns={"pred": "confirmation_pred"}
        ),
        on=keys,
        validate="one_to_one",
    )

    assert len(matched) == 10080

    np.testing.assert_allclose(
        matched["pred"],
        matched["confirmation_pred"],
        rtol=1e-6,
        atol=1e-5,
    )

    print("[PASS] Confirmation point forecasts reproduced")

    rows = []

    for (variant, level), group in frame.groupby(
        ["variant", "level"]
    ):
        metrics = score(group, target="y_raw")

        extra = calculate_metrics(group)

        rows.append({
            "variant": variant,
            "level": level,
            **metrics,
            "coverage_pct": extra["coverage_pct"],
            "mean_interval_width": (
                extra["mean_interval_width"]
            ),
        })

    metrics = pd.DataFrame(rows)

    assert len(metrics) == 10

    block_rows = []

    for (variant, level, block), group in frame.groupby(
        ["variant", "level", "block"]
    ):
        block_rows.append({
            "variant": variant,
            "level": level,
            "block": block,
            **score(group, target="y_raw"),
        })

    block_metrics = pd.DataFrame(block_rows)

    lead_rows = []

    for (variant, level, bucket), group in frame.groupby(
        ["variant", "level", "bucket"]
    ):
        lead_rows.append({
            "variant": variant,
            "level": level,
            "bucket": bucket,
            **score(group, target="y_raw"),
        })

    lead_metrics = pd.DataFrame(lead_rows)

    comparison = metrics.pivot(
        index="level",
        columns="variant",
        values="WMAPE",
    ).reset_index()

    comparison["refit_WMAPE_pct"] = (
        comparison["best_refit"] * 100
    )

    comparison["norefit_WMAPE_pct"] = (
        comparison["best_norefit"] * 100
    )

    comparison["refit_improvement_pct"] = (
        1
        - comparison["best_refit"]
        / comparison["best_norefit"]
    ) * 100

    # Compare with statistical baselines on matched keys.
    baseline_rows = []

    baseline_names = [
        "seasonal_naive",
        "trailing_mean_28",
        "same_dow_mean_4w",
    ]

    for level, group in reference.groupby("level"):
        for baseline in baseline_names:
            temp = group.copy()
            temp["pred"] = temp[baseline]

            baseline_rows.append({
                "level": level,
                "baseline": baseline,
                **score(temp, target="y_raw"),
            })

    baseline_metrics = pd.DataFrame(baseline_rows)

    best = baseline_metrics.sort_values(
        "WMAPE"
    ).drop_duplicates("level")

    best = best[
        ["level", "baseline", "WMAPE"]
    ].rename(columns={
        "baseline": "best_baseline",
        "WMAPE": "baseline_WMAPE",
    })

    comparison = comparison.merge(
        best,
        on="level",
        validate="one_to_one",
    )

    comparison["baseline_WMAPE_pct"] = (
        comparison["baseline_WMAPE"] * 100
    )

    comparison["refit_skill_pct"] = (
        1
        - comparison["best_refit"]
        / comparison["baseline_WMAPE"]
    ) * 100

    comparison["norefit_skill_pct"] = (
        1
        - comparison["best_norefit"]
        / comparison["baseline_WMAPE"]
    ) * 100

    print("\n===== FINAL WMAPE COMPARISON =====")

    print(comparison[[
        "level",
        "refit_WMAPE_pct",
        "norefit_WMAPE_pct",
        "baseline_WMAPE_pct",
        "refit_improvement_pct",
        "refit_skill_pct",
        "norefit_skill_pct",
        "best_baseline",
    ]].round(4).to_string(index=False))

    print("\n===== INTERVAL COVERAGE (%) =====")

    print(
        metrics.pivot(
            index="level",
            columns="variant",
            values="coverage_pct",
        ).round(3).to_string()
    )

    print("\n===== WMAPE BY BLOCK (%) =====")

    print(
        (
            block_metrics.pivot(
                index=["level", "block"],
                columns="variant",
                values="WMAPE",
            ) * 100
        ).round(4).to_string()
    )

    print("\n===== FIT AND PREDICT TIMES =====")

    print(
        fits.groupby("variant").agg(
            model_fits=("unique_id", "size"),
            fit_seconds=("fit_seconds", "sum"),
            predict_seconds=("predict_seconds", "sum"),
        ).to_string()
    )

    frame.to_parquet(
        out / "final_comparison_val.parquet",
        index=False,
        compression="zstd",
    )

    for name, table in [
        ("metrics", metrics),
        ("by_block", block_metrics),
        ("by_bucket", lead_metrics),
        ("fits", fits),
        ("baseline_metrics", baseline_metrics),
        ("comparison", comparison),
    ]:
        table.to_csv(
            REPORTS_DIR
            / f"prophet_final_{name}.csv",
            index=False,
        )

    for row in metrics.to_dict("records"):
        variant = row["variant"]
        level = row["level"]

        timing = fits.loc[
            fits["variant"].eq(variant)
            & fits["level"].eq(level)
        ]

        example = data.loc[
            data["level"].eq(level)
        ]

        uid = example["unique_id"].iloc[0]

        history = training_history(
            example.loc[
                example["unique_id"].eq(uid)
            ],
            train_end,
        )

        params = final_params(level, history)

        if level == "series":
            params["yearly_seasonality"] = (
                "5_if_730_days_else_disabled"
            )

        log_experiment(
            model="prophet",
            variant=variant,
            params={
                **params,
                "arena": level,
                "regressors": [],
                "holidays": True,
                "refit_each_origin": (
                    variant == "best_refit"
                ),
            },
            metrics=row,
            split="val",
            feature_set="calendar_only",
            horizon_or_bucket=f"{level}:1-30",
            train_seconds=float(
                timing["fit_seconds"].sum()
            ),
            predict_seconds=float(
                timing["predict_seconds"].sum()
            ),
            seed=42,
            notes=(
                "Matched validation rows; "
                "refit versus fixed training cutoff"
            ),
        )

    summary = {
        "status": "final_comparison_completed",
        "aggregate_candidate": "raw_grid_winner",
        "series_candidate": "regularized_grid_winner",
        "refit_fits": 336,
        "norefit_fits": 84,
        "total_fits": 420,
        "forecast_rows": len(frame),
        "metric_rows": len(metrics),
        "block_metric_rows": len(block_metrics),
        "bucket_metric_rows": len(lead_metrics),
        "experiment_records": len(metrics),
        "train_end": str(train_end.date()),
        "validation_end": str(val_end.date()),
        "interval_width": 0.9,
        "uncertainty_samples": 1000,
        "fallback_rows": 0,
        "matched_evaluation_rows": True,
        "first_block_point_equivalence": True,
        "confirmation_reproduced": True,
        "test_targets_loaded": False,
        "configuration_frozen": False,
        "wall_seconds": (
            time.perf_counter() - started
        ),
    }

    (
        REPORTS_DIR
        / "prophet_final_summary.json"
    ).write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n===== FINAL SUMMARY =====")
    print(json.dumps(summary, indent=2))

    print("ALL REFIT VS NO-REFIT CHECKS PASSED")


if __name__ == "__main__":
    main()
