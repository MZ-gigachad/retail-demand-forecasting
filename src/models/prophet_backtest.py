"""Rolling-origin Prophet validation with matched baselines."""

import json
import logging
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.config import PROCESSED_DIR, REPORTS_DIR
from src.evaluation.backtest import score, split_blocks
from src.evaluation.tracking import log_experiment
from src.models.prophet_batch import (
    seasonal_naive_forecast,
    series_params,
)
from src.models.prophet_intervals import interval_metrics
from src.models.prophet_model import ProphetForecaster

VARIANT = "rolling_calendar_only"

BASELINES = [
    "seasonal_naive",
    "trailing_mean_28",
    "same_dow_mean_4w",
]

KEYS = ["level", "unique_id", "Date"]


def matched_baselines(history, future):
    history = history.sort_values("ds").tail(28)

    if len(history) != 28:
        raise ValueError("Expected 28 historical days")

    if not history["ds"].diff().dropna().eq(
        pd.Timedelta(days=1)
    ).all():
        raise ValueError("Noncontinuous baseline history")

    values = history["y"].to_numpy(dtype=float)

    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid historical targets")

    result = seasonal_naive_forecast(history, future)

    result = result[["ds", "pred"]].rename(
        columns={"pred": "seasonal_naive"}
    )

    result["trailing_mean_28"] = values.mean()

    weekday_means = history.groupby(
        history["ds"].dt.dayofweek
    )["y"].mean()

    result["same_dow_mean_4w"] = (
        result["ds"].dt.dayofweek.map(weekday_means)
    )

    assert np.isfinite(result[BASELINES]).all().all()

    return result


def run_one(data, holidays, block):
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    logging.getLogger("prophet").setLevel(logging.WARNING)

    data = data.sort_values("ds").reset_index(drop=True)

    origin = pd.Timestamp(block["origin"])
    start = pd.Timestamp(block["start"])
    end = pd.Timestamp(block["end"])

    data = data.loc[data["ds"].le(end)].copy()

    uid = str(data["unique_id"].iloc[0])
    level = str(data["level"].iloc[0])

    history = data.loc[
        data["ds"].le(origin)
    ].copy()

    assert history["ds"].max() == origin

    future = pd.DataFrame({
        "ds": pd.date_range(start, end)
    })

    actual = data.loc[
        data["ds"].between(start, end),
        ["ds", "y", "y_raw"],
    ].rename(columns={"y": "y_clean"})

    assert pd.DatetimeIndex(actual["ds"]).equals(
        pd.DatetimeIndex(future["ds"])
    )

    params = {
        **series_params(level, history),
        "interval_width": 0.9,
        "uncertainty_samples": 1000,
    }

    model = ProphetForecaster(
        params=params,
        holidays=holidays,
        regressors=[],
        variant=VARIANT,
    )

    error = None
    started = time.perf_counter()

    try:
        forecast = model.backtest_one(data, block)

        assert model.fit_end == origin

    except Exception as exc:
        error = {
            "unique_id": uid,
            "level": level,
            "block": int(block["block"]),
            "origin": str(origin.date()),
            "error_type": type(exc).__name__,
            "error": str(exc),
        }

        forecast = seasonal_naive_forecast(
            history, future
        ).rename(columns={"ds": "Date"})

    forecast["unique_id"] = uid
    forecast["level"] = level

    if level == "series":
        for col in ["Store_ID", "Product_ID"]:
            forecast[col] = data[col].iloc[0]

    forecast["origin"] = origin
    forecast["forecast_origin"] = origin
    forecast["block"] = int(block["block"])

    forecast["lead_time"] = (
        forecast["Date"] - origin
    ).dt.days

    forecast["bucket"] = np.select(
        [
            forecast["lead_time"].le(7),
            forecast["lead_time"].le(14),
        ],
        ["1-7", "8-14"],
        default="15-30",
    )

    forecast["h_model"] = np.select(
        [
            forecast["lead_time"].le(7),
            forecast["lead_time"].le(14),
        ],
        [7, 14],
        default=30,
    )

    forecast["forecast_horizon"] = 30
    forecast["split"] = "val"
    forecast["model"] = "prophet"
    forecast["variant"] = VARIANT
    forecast["fallback"] = int(error is not None)
    forecast["conditional"] = False
    forecast["interval_width"] = 0.9
    forecast["uncertainty_samples"] = 1000

    forecast["actual_model"] = (
        "seasonal_naive" if error else "prophet"
    )

    forecast = forecast.merge(
        actual.rename(columns={"ds": "Date"}),
        on="Date",
        validate="one_to_one",
    )

    baseline = matched_baselines(
        history, future
    ).rename(columns={"ds": "Date"})

    forecast = forecast.merge(
        baseline,
        on="Date",
        validate="one_to_one",
    )

    assert len(forecast) == 30
    assert forecast["lead_time"].tolist() == list(range(1, 31))
    assert np.isfinite(forecast["pred"]).all()
    assert forecast["pred"].ge(0).all()

    if error is None:
        interval_metrics(forecast, 0.9)

    diagnostics = {
        "unique_id": uid,
        "level": level,
        "block": int(block["block"]),
        "origin": str(origin.date()),
        "training_rows": len(history),
        "yearly_seasonality": params["yearly_seasonality"],
        "fit_seconds": model.fit_seconds,
        "predict_seconds": model.predict_seconds,
        "elapsed_seconds": time.perf_counter() - started,
        "fallback": int(error is not None),
        "negative_predictions": model.negative_predictions,
        "interval_adjustments": model.interval_adjustments,
        "n_changepoints": model.n_changepoints,
        "n_active_changepoints": model.n_active_changepoints,
    }

    return forecast, diagnostics, error


def verify_exact_keys(actual, expected, keys):
    if actual.duplicated(keys).any():
        raise ValueError("Duplicate forecast keys")

    if expected.duplicated(keys).any():
        raise ValueError("Duplicate evaluation keys")

    left = pd.MultiIndex.from_frame(actual[keys])
    right = pd.MultiIndex.from_frame(expected[keys])

    if (
        len(left) != len(right)
        or len(left.difference(right))
        or len(right.difference(left))
    ):
        raise ValueError("Forecast and evaluation keys differ")


def metric_rows(frame, dimension=None):
    records = []

    group_cols = ["level"]

    if dimension is not None:
        group_cols.append(dimension)

    for group_key, group in frame.groupby(group_cols):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)

        labels = dict(zip(group_cols, group_key))

        baseline_scores = {}

        for name in ["prophet"] + BASELINES:
            temp = group.copy()

            if name != "prophet":
                temp["pred"] = temp[name]

            metrics = score(temp, target="y_raw")

            baseline_scores[name] = metrics["WMAPE"]

            records.append({
                **labels,
                "model": name,
                "target": "y_raw",
                "fallback_rows": (
                    int(group["fallback"].sum())
                    if name == "prophet" else 0
                ),
                **metrics,
            })

        best = min(
            BASELINES,
            key=lambda name: baseline_scores[name],
        )

        best_wmape = baseline_scores[best]

        for row in records[-4:]:
            row["best_baseline"] = best
            row["best_baseline_WMAPE"] = best_wmape

            row["skill_vs_best_baseline"] = (
                1 - row["WMAPE"] / best_wmape
                if best_wmape > 0 else np.nan
            )

    return pd.DataFrame(records)


def main():
    root = PROCESSED_DIR / "prophet"

    blocks = split_blocks("val")
    end = pd.Timestamp(blocks[-1]["end"])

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

    assert data["ds"].max() == end
    assert not data["split"].eq("test").any()

    groups = [
        group.copy()
        for _, group in data.groupby(
            ["level", "unique_id"], sort=True
        )
    ]

    assert len(groups) == 84
    assert len(blocks) == 4

    out = PROCESSED_DIR / "forecasts" / "prophet"
    out.mkdir(parents=True, exist_ok=True)

    forecasts = []
    diagnostics = []
    errors = []

    started = time.perf_counter()

    print("===== ROLLING BACKTEST CONFIGURATION =====")
    print("Series: 84")
    print("Blocks: 4")
    print("Attempted fits: 336")
    print("Workers: 2")
    print("Interval width: 90%")
    print("Uncertainty samples: 1000")
    print("External future regressors: None")

    for block in blocks:
        number = int(block["block"])

        print(f"\n===== VALIDATION BLOCK {number} =====")
        print(f"Origin: {block['origin']}")
        print(f"Forecast: {block['start']} to {block['end']}")

        block_started = time.perf_counter()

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

        frame = pd.concat(
            [item[0] for item in results],
            ignore_index=True,
        )

        expected = data.loc[
            data["ds"].between(
                block["start"], block["end"]
            ),
            ["level", "unique_id", "ds"],
        ].rename(columns={"ds": "Date"})

        verify_exact_keys(frame, expected, KEYS)

        assert len(frame) == 2520

        block_diagnostics = pd.DataFrame(
            [item[1] for item in results]
        )

        block_errors = [
            item[2] for item in results
            if item[2] is not None
        ]

        frame.to_parquet(
            out / f"{VARIANT}_block{number}_val.parquet",
            index=False,
            compression="zstd",
        )

        block_diagnostics.to_csv(
            REPORTS_DIR / f"prophet_block{number}_fits.csv",
            index=False,
        )

        pd.DataFrame(
            block_errors,
            columns=[
                "unique_id", "level", "block", "origin",
                "error_type", "error",
            ],
        ).to_csv(
            REPORTS_DIR / f"prophet_block{number}_errors.csv",
            index=False,
        )

        forecasts.append(frame)
        diagnostics.append(block_diagnostics)
        errors.extend(block_errors)

        print(f"[PASS] Block {number}: 2520 rows saved")
        print(f"Fallback fits: {len(block_errors)}")
        print(
            f"Block runtime: "
            f"{time.perf_counter() - block_started:.2f}s"
        )

    forecast = pd.concat(
        forecasts, ignore_index=True
    )

    fits = pd.concat(
        diagnostics, ignore_index=True
    )

    assert len(forecast) == 10080
    assert len(fits) == 336
    assert not forecast.duplicated(KEYS).any()

    assert forecast.groupby(
        ["level", "unique_id", "block"]
    ).size().eq(30).all()

    assert forecast["split"].eq("val").all()

    assert (
        forecast["Date"] - forecast["origin"]
    ).dt.days.eq(forecast["lead_time"]).all()

    # Confirm selected series against the rolling evaluation index.
    individual = forecast.loc[
        forecast["level"].eq("series")
    ].copy()

    series_keys = ["Store_ID", "Product_ID"]
    eval_keys = ["Date"] + series_keys

    index = pd.read_parquet(
        PROCESSED_DIR / "eval_index_rolling_val_candidate.parquet"
    )

    selected_keys = individual[
        series_keys
    ].drop_duplicates()

    expected_individual = index.merge(
        selected_keys,
        on=series_keys,
        validate="many_to_one",
    )

    verify_exact_keys(
        individual,
        expected_individual,
        eval_keys,
    )

    assert len(individual) == 4800

    # Verify the aggregate truth against the fixed cohort.
    aggregate = forecast.loc[
        forecast["level"].ne("series")
    ].copy()

    aggregate_truth = levels.loc[
        levels["split"].eq("val"),
        ["level", "unique_id", "ds", "y_raw", "y"],
    ].rename(columns={
        "ds": "Date",
        "y_raw": "expected_raw",
        "y": "expected_clean",
    })

    verify_exact_keys(
        aggregate, aggregate_truth, KEYS
    )

    checked = aggregate.merge(
        aggregate_truth,
        on=KEYS,
        validate="one_to_one",
    )

    np.testing.assert_allclose(
        checked["y_raw"], checked["expected_raw"]
    )

    np.testing.assert_allclose(
        checked["y_clean"], checked["expected_clean"]
    )

    assert len(aggregate) == 5280

    print("\n===== EVALUATION BASIS =====")
    print("[PASS] Exact selected-series evaluation keys")
    print("[PASS] Exact fixed-cohort aggregate keys")
    print("[PASS] Aggregate target reconciliation")

    # Independently reproduce the existing selected-series baselines.
    for name in BASELINES:
        baseline = pd.read_parquet(
            PROCESSED_DIR / "forecasts" / "baselines"
            / f"{name}_val.parquet"
        )

        matched = individual.merge(
            baseline[eval_keys + ["pred", "y_raw"]].rename(
                columns={
                    "pred": "reference_pred",
                    "y_raw": "reference_raw",
                }
            ),
            on=eval_keys,
            validate="one_to_one",
        )

        assert len(matched) == 4800

        np.testing.assert_allclose(
            matched[name],
            matched["reference_pred"],
            rtol=1e-8,
            atol=1e-8,
        )

        np.testing.assert_allclose(
            matched["y_raw"],
            matched["reference_raw"],
        )

        print(f"[PASS] Existing baseline reproduced: {name}")

    overall = metric_rows(forecast)
    by_block = metric_rows(forecast, "block")
    by_bucket = metric_rows(forecast, "bucket")
    by_lead = metric_rows(forecast, "lead_time")

    coverage_rows = []

    for level, group in forecast.groupby("level"):
        valid = group.loc[group["fallback"].eq(0)]

        if not valid.empty:
            coverage_rows.append({
                "level": level,
                "fallback_rows": int(group["fallback"].sum()),
                **interval_metrics(valid, 0.9),
            })

    coverage = pd.DataFrame(coverage_rows)

    forecast.to_parquet(
        out / f"{VARIANT}_val.parquet",
        index=False,
        compression="zstd",
    )

    fits.to_csv(
        REPORTS_DIR / "prophet_rolling_fits.csv",
        index=False,
    )

    pd.DataFrame(
        errors,
        columns=[
            "unique_id", "level", "block", "origin",
            "error_type", "error",
        ],
    ).to_csv(
        REPORTS_DIR / "prophet_errors.csv",
        index=False,
    )

    for name, table in [
        ("metrics", overall),
        ("by_block", by_block),
        ("by_bucket", by_bucket),
        ("by_lead", by_lead),
        ("coverage", coverage),
    ]:
        table.to_csv(
            REPORTS_DIR / f"prophet_rolling_{name}.csv",
            index=False,
        )

    print("\n===== MATCHED BASELINE COMPARISON =====")

    display = overall.copy()

    display["WMAPE_pct"] = display["WMAPE"] * 100

    display["skill_pct"] = (
        display["skill_vs_best_baseline"] * 100
    )

    print(display[[
        "level", "model", "WMAPE_pct",
        "MAE", "RMSE", "Bias",
        "skill_pct", "n",
    ]].sort_values(
        ["level", "WMAPE_pct"]
    ).to_string(index=False))

    print("\n===== WMAPE BY LEAD BUCKET =====")

    print(
        by_bucket.assign(
            WMAPE_pct=by_bucket["WMAPE"] * 100
        ).pivot(
            index=["level", "bucket"],
            columns="model",
            values="WMAPE_pct",
        ).round(3).to_string()
    )

    print("\n===== INTERVAL COVERAGE =====")
    print(coverage.to_string(index=False))

    for level, group in forecast.groupby("level"):
        timing = fits.loc[fits["level"].eq(level)]

        log_experiment(
            model="prophet",
            variant=f"{VARIANT}_{level}",
            params={
                "interval_width": 0.9,
                "uncertainty_samples": 1000,
                "regressors": [],
                "refit_per_block": True,
                "workers": 2,
            },
            metrics=score(group, target="y_raw"),
            split="val",
            feature_set="calendar_only",
            horizon_or_bucket="1-30",
            train_seconds=float(
                timing["fit_seconds"].sum()
            ),
            predict_seconds=float(
                timing["predict_seconds"].sum()
            ),
            seed=42,
            notes=(
                "Four rolling validation origins; "
                f"level={level}; "
                f"fallback_rows={int(group['fallback'].sum())}"
            ),
        )

    fallback_count = int(fits["fallback"].sum())

    assert fallback_count == len(errors)

    summary = {
        "status": "rolling_backtest_completed",
        "variant": VARIANT,
        "validation_blocks": 4,
        "attempted_fits": 336,
        "successful_prophet_fits": 336 - fallback_count,
        "fallback_fits": fallback_count,
        "fallback_share": fallback_count / 336,
        "forecast_rows": len(forecast),
        "aggregate_rows": len(aggregate),
        "selected_series_rows": len(individual),
        "workers": 2,
        "interval_width": 0.9,
        "uncertainty_samples": 1000,
        "negative_predictions_clipped": int(
            fits["negative_predictions"].sum()
        ),
        "interval_adjustments": int(
            fits["interval_adjustments"].sum()
        ),
        "wall_seconds": time.perf_counter() - started,
        "total_fit_seconds": float(
            fits["fit_seconds"].sum()
        ),
        "exact_evaluation_keys_verified": True,
        "selected_baselines_reproduced": True,
        "aggregate_population": "fixed_cohort",
        "cross_model_comparison_finalized": False,
        "test_targets_loaded": False,
        "production_model": False,
    }

    (REPORTS_DIR / "prophet_rolling_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n===== FINAL BACKTEST SUMMARY =====")
    print(json.dumps(summary, indent=2))

    print("\nALL TASK 7 CHECKS PASSED")


if __name__ == "__main__":
    main()
