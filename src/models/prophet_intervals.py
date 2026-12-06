"""Prophet interval sensitivity analysis on validation data."""

import json
import logging
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.config import PROCESSED_DIR, REPORTS_DIR
from src.evaluation.backtest import split_blocks
from src.evaluation.metrics import report
from src.evaluation.tracking import log_experiment
from src.models.prophet_batch import series_params
from src.models.prophet_model import ProphetForecaster

SETTINGS = [
    (0.8, 300),
    (0.8, 1000),
    (0.9, 300),
    (0.9, 1000),
]


def interval_metrics(frame, nominal):
    cols = ["y_raw", "pred", "pred_lo", "pred_hi"]

    values = frame[cols].to_numpy(dtype=float)

    if len(values) == 0:
        raise ValueError("Empty interval evaluation")

    if not np.isfinite(values).all():
        raise ValueError("Non-finite interval values")

    if (values < 0).any():
        raise ValueError("Negative interval values")

    y, pred, lo, hi = values.T

    if ((lo > pred) | (pred > hi)).any():
        raise ValueError("Invalid interval ordering")

    if not 0 < nominal < 1:
        raise ValueError("Invalid nominal coverage")

    width = hi - lo
    alpha = 1 - nominal

    covered = (y >= lo) & (y <= hi)

    interval_score = (
        width
        + (2 / alpha) * np.maximum(lo - y, 0)
        + (2 / alpha) * np.maximum(y - hi, 0)
    )

    return {
        "nominal_coverage": nominal,
        "coverage": float(covered.mean()),
        "coverage_gap": float(covered.mean() - nominal),
        "mean_width": float(width.mean()),
        "median_width": float(np.median(width)),
        "below_interval": float((y < lo).mean()),
        "above_interval": float((y > hi).mean()),
        "mean_interval_score": float(interval_score.mean()),
        "n": len(frame),
    }


def run_one(data, holidays, block):
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    logging.getLogger("prophet").setLevel(logging.WARNING)

    data = data.sort_values("ds").reset_index(drop=True)

    origin = pd.Timestamp(block["origin"])
    start = pd.Timestamp(block["start"])
    end = pd.Timestamp(block["end"])

    level = str(data["level"].iloc[0])
    uid = str(data["unique_id"].iloc[0])

    history = data.loc[
        data["ds"].le(origin),
        ["ds", "y"],
    ].copy()

    actual = data.loc[
        data["ds"].between(start, end),
        ["ds", "y", "y_raw"],
    ].copy()

    expected = pd.date_range(start, end, freq="D")

    assert pd.DatetimeIndex(actual["ds"]).equals(expected)
    assert history["ds"].max() == origin

    model = ProphetForecaster(
        params=series_params(level, history),
        holidays=holidays,
        regressors=[],
    )

    model.fit(history, origin=origin)

    assert model.fit_end == origin

    future = pd.DataFrame({"ds": expected})

    results = []
    timings = []
    reference = None

    for width, samples in SETTINGS:
        model.model.interval_width = width
        model.model.uncertainty_samples = samples

        result = model.predict(future)

        if reference is None:
            reference = result["pred"].to_numpy().copy()
        else:
            np.testing.assert_allclose(
                reference,
                result["pred"],
                rtol=0,
                atol=1e-8,
            )

        result = result.merge(
            actual.rename(columns={"y": "y_clean"}),
            on="ds",
            validate="one_to_one",
        ).rename(columns={"ds": "Date"})

        result["unique_id"] = uid
        result["level"] = level

        if level == "series":
            for col in ["Store_ID", "Product_ID"]:
                result[col] = data[col].iloc[0]

        result["origin"] = origin
        result["forecast_origin"] = origin
        result["block"] = int(block["block"])

        result["lead_time"] = (
            result["Date"] - origin
        ).dt.days

        result["bucket"] = np.select(
            [
                result["lead_time"].le(7),
                result["lead_time"].le(14),
            ],
            ["1-7", "8-14"],
            default="15-30",
        )

        result["h_model"] = np.select(
            [
                result["lead_time"].le(7),
                result["lead_time"].le(14),
            ],
            [7, 14],
            default=30,
        )

        result["forecast_horizon"] = 30
        result["split"] = "val"
        result["model"] = "prophet"
        result["variant"] = (
            f"interval_{int(width * 100)}_{samples}"
        )

        result["interval_width"] = width
        result["uncertainty_samples"] = samples
        result["fallback"] = 0
        result["conditional"] = False

        metrics = interval_metrics(result, width)

        timings.append({
            "unique_id": uid,
            "level": level,
            "variant": result["variant"].iloc[0],
            "interval_width": width,
            "uncertainty_samples": samples,
            "shared_fit_seconds": model.fit_seconds,
            "predict_seconds": model.predict_seconds,
            "negative_predictions": model.negative_predictions,
            "interval_adjustments": model.interval_adjustments,
            **metrics,
        })

        results.append(result)

    return pd.concat(results, ignore_index=True), timings


def main():
    root = PROCESSED_DIR / "prophet"

    block = split_blocks("val")[0]
    end = pd.Timestamp(block["end"])

    levels = pd.read_parquet(
        root / "levels_cohort.parquet",
        filters=[("ds", "<=", end)],
    )

    selected = pd.read_parquet(
        root / "series_selected_cohort.parquet",
        filters=[("ds", "<=", end)],
    )

    holidays = pd.read_parquet(
        root / "holidays_normalized.parquet"
    )

    data = pd.concat(
        [levels, selected],
        ignore_index=True,
    )

    assert not data["split"].eq("test").any()
    assert data["ds"].max() == end

    groups = [
        group.copy()
        for _, group in data.groupby(
            ["level", "unique_id"], sort=True
        )
    ]

    assert len(groups) == 84

    print("===== INTERVAL EXPERIMENT =====")
    print("Series: 84")
    print("Configurations: 4")
    print("Model fits: 84")
    print("Prediction runs: 336")
    print("Workers: 2")
    print("Validation block: 0")

    started = time.perf_counter()

    results = Parallel(
        n_jobs=2,
        backend="loky",
        verbose=10,
    )(
        delayed(run_one)(
            group, holidays, block
        )
        for group in groups
    )

    elapsed = time.perf_counter() - started

    forecasts = pd.concat(
        [item[0] for item in results],
        ignore_index=True,
    )

    diagnostics = pd.DataFrame([
        row
        for item in results
        for row in item[1]
    ])

    assert len(forecasts) == 10080
    assert len(diagnostics) == 336

    assert not forecasts.duplicated([
        "variant", "level", "unique_id", "Date"
    ]).any()

    assert forecasts.groupby([
        "variant", "level", "unique_id"
    ]).size().eq(30).all()

    assert forecasts["split"].eq("val").all()

    assert forecasts["forecast_origin"].eq(
        pd.Timestamp(block["origin"])
    ).all()

    assert forecasts["lead_time"].between(1, 30).all()

    rows = []

    for (variant, level), group in forecasts.groupby(
        ["variant", "level"]
    ):
        nominal = float(group["interval_width"].iloc[0])

        timing = diagnostics.loc[
            diagnostics["variant"].eq(variant)
            & diagnostics["level"].eq(level)
        ]

        rows.append({
            "variant": variant,
            "level": level,
            "uncertainty_samples": int(
                group["uncertainty_samples"].iloc[0]
            ),
            "series_count": group["unique_id"].nunique(),
            "predict_seconds": float(
                timing["predict_seconds"].sum()
            ),
            "interval_adjustments": int(
                timing["interval_adjustments"].sum()
            ),
            "negative_predictions": int(
                timing["negative_predictions"].sum()
            ),
            **interval_metrics(group, nominal),
        })

    metrics = pd.DataFrame(rows)

    stability_rows = []

    for width in [0.8, 0.9]:
        subset = metrics.loc[
            metrics["nominal_coverage"].eq(width)
        ]

        for level, group in subset.groupby("level"):
            by_samples = group.set_index(
                "uncertainty_samples"
            )

            low = by_samples.loc[300]
            high = by_samples.loc[1000]

            width_change = (
                abs(low["mean_width"] - high["mean_width"])
                / max(high["mean_width"], 1e-12)
            )

            coverage_change = abs(
                low["coverage"] - high["coverage"]
            )

            stability_rows.append({
                "level": level,
                "nominal_coverage": width,
                "relative_width_change": width_change,
                "coverage_change": coverage_change,
                "stable": bool(
                    width_change <= 0.05
                    and coverage_change <= 0.02
                ),
            })

    stability = pd.DataFrame(stability_rows)

    forecast_dir = (
        PROCESSED_DIR / "forecasts" / "prophet"
    )

    forecast_dir.mkdir(
        parents=True, exist_ok=True
    )

    for variant, group in forecasts.groupby("variant"):
        group.to_parquet(
            forecast_dir / f"{variant}_block0_val.parquet",
            index=False,
            compression="zstd",
        )

    metrics.to_csv(
        REPORTS_DIR / "prophet_interval_metrics.csv",
        index=False,
    )

    diagnostics.to_csv(
        REPORTS_DIR / "prophet_interval_series.csv",
        index=False,
    )

    stability.to_csv(
        REPORTS_DIR / "prophet_interval_stability.csv",
        index=False,
    )

    print("\n===== INTERVAL PERFORMANCE =====")

    display = metrics.copy()

    display["coverage_pct"] = display["coverage"] * 100

    display["gap_pp"] = display["coverage_gap"] * 100

    print(display[[
        "variant", "level", "coverage_pct",
        "gap_pp", "mean_width",
        "mean_interval_score", "n",
    ]].to_string(index=False))

    print("\n===== SAMPLE STABILITY =====")

    display = stability.copy()

    display["width_change_pct"] = (
        display["relative_width_change"] * 100
    )

    display["coverage_change_pp"] = (
        display["coverage_change"] * 100
    )

    print(display[[
        "level", "nominal_coverage",
        "width_change_pct", "coverage_change_pp",
        "stable",
    ]].to_string(index=False))

    print("\n===== EXPERIMENT LOGGING =====")

    for (variant, level), group in forecasts.groupby(
        ["variant", "level"]
    ):
        timing = diagnostics.loc[
            diagnostics["variant"].eq(variant)
            & diagnostics["level"].eq(level)
        ]

        nominal = float(group["interval_width"].iloc[0])

        im = interval_metrics(group, nominal)

        log_experiment(
            model="prophet",
            variant=f"{variant}_{level}",
            params={
                "interval_width": nominal,
                "uncertainty_samples": int(
                    group["uncertainty_samples"].iloc[0]
                ),
                "regressors": [],
                "shared_fit": True,
            },
            metrics=report(group, y="y_raw", p="pred"),
            split="val",
            feature_set="calendar_only",
            horizon_or_bucket="block0_1-30",
            train_seconds=0.0,
            predict_seconds=float(
                timing["predict_seconds"].sum()
            ),
            seed=42,
            notes=(
                "Interval sensitivity; shared model fit. "
                f"Coverage={im['coverage']:.6f}; "
                f"Mean width={im['mean_width']:.6f}"
            ),
        )

    # Backfill the initial Task 3 experiment once.
    initial = json.loads(
        (REPORTS_DIR / "prophet_initial_summary.json")
        .read_text(encoding="utf-8")
    )

    experiments = pd.read_csv(
        REPORTS_DIR / "experiments.csv"
    )

    exists = (
        experiments["model"].eq("prophet")
        & experiments["variant"].eq(
            "initial_calendar_only"
        )
    ).any()

    if not exists:
        log_experiment(
            model="prophet",
            variant="initial_calendar_only",
            params=initial["parameters"],
            metrics=initial["raw_metrics"],
            split="val",
            feature_set="calendar_only",
            horizon_or_bucket="block0_1-30",
            train_seconds=initial["train_seconds"],
            predict_seconds=initial["predict_seconds"],
            seed=42,
            notes="Task 3 initial total forecast; logged retrospectively.",
        )

        print("[PASS] Task 3 experiment backfilled")

    summary = {
        "status": "interval_analysis_completed",
        "series_count": 84,
        "model_fits": 84,
        "prediction_runs": 336,
        "forecast_rows": len(forecasts),
        "configurations": 4,
        "metric_rows": len(metrics),
        "stable_comparisons": int(stability["stable"].sum()),
        "total_stability_comparisons": len(stability),
        "width_stability_threshold": 0.05,
        "coverage_stability_threshold": 0.02,
        "negative_predictions": int(
            diagnostics["negative_predictions"].sum()
        ),
        "interval_adjustments": int(
            diagnostics["interval_adjustments"].sum()
        ),
        "wall_seconds": elapsed,
        "shared_fit_seconds": float(
            diagnostics.drop_duplicates(
                ["level", "unique_id"]
            )["shared_fit_seconds"].sum()
        ),
        "point_predictions_invariant": True,
        "test_targets_loaded": False,
        "production_intervals_calibrated": False,
    }

    (REPORTS_DIR / "prophet_interval_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n===== FINAL SUMMARY =====")
    print(json.dumps(summary, indent=2))

    print("[PASS] All interval bounds ordered")
    print("[PASS] All predictions nonnegative")
    print("[PASS] Point forecasts unchanged across settings")
    print("[PASS] All four forecast files saved")
    print("[PASS] Validation-only interval analysis")
    print("\nALL TASK 6 CHECKS PASSED")


if __name__ == "__main__":
    main()
