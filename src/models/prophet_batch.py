"""Batch Prophet development smoke experiment."""

import argparse
import json
import logging
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.config import CFG, PROCESSED_DIR, REPORTS_DIR
from src.evaluation.metrics import report
from src.evaluation.tracking import log_experiment
from src.models.prophet_model import ProphetForecaster


def seasonal_naive_forecast(history, future):
    """Repeat the final seven observed days without future updates."""
    history = history.sort_values("ds")

    last = history.tail(7)

    if len(last) != 7:
        raise ValueError("Fallback requires seven historical days")

    if not last["ds"].diff().dropna().eq(
        pd.Timedelta(days=1)
    ).all():
        raise ValueError("Fallback history must be continuous")

    values = last["y"].to_numpy(dtype=float)

    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid fallback history")

    leads = (
        pd.to_datetime(future["ds"]) - last["ds"].max()
    ).dt.days.to_numpy()

    if (leads <= 0).any():
        raise ValueError("Fallback dates must follow origin")

    result = future[["ds"]].copy()

    result["pred"] = values[(leads - 1) % 7]

    # No fabricated uncertainty estimates for fallback.
    result["pred_lo"] = np.nan
    result["pred_hi"] = np.nan

    return result


def series_params(level, history):
    """Use smoother yearly seasonality for individual series."""
    if level == "series":
        span = (
            history["ds"].max() - history["ds"].min()
        ).days

        return {
            "yearly_seasonality": 5 if span >= 730 else False,
        }

    return {"yearly_seasonality": 10}


def run_one(data, holidays, origin, dates):
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    logging.getLogger("prophet").setLevel(logging.WARNING)

    data = data.sort_values("ds").reset_index(drop=True)

    uid = str(data["unique_id"].iloc[0])
    level = str(data["level"].iloc[0])

    history = data.loc[
        data["ds"].le(origin),
        ["ds", "y"],
    ].copy()

    assert not history.empty
    assert history["ds"].max() == origin

    assert history["ds"].diff().dropna().eq(
        pd.Timedelta(days=1)
    ).all()

    future = pd.DataFrame({"ds": dates})

    params = series_params(level, history)

    model = ProphetForecaster(
        params=params,
        holidays=holidays,
        regressors=[],
        variant="smoke_norefit_calendar_only",
    )

    fallback = 0
    error = None
    started = time.perf_counter()

    try:
        model.fit(history, origin=origin)

        assert model.fit_end == origin

        forecast = model.predict(future)

    except Exception as exc:
        fallback = 1

        error = {
            "unique_id": uid,
            "level": level,
            "origin": str(origin.date()),
            "stage": "task5_smoke",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }

        forecast = seasonal_naive_forecast(
            history, future
        )

    elapsed = time.perf_counter() - started

    forecast = forecast.rename(
        columns={"ds": "Date"}
    )

    forecast["unique_id"] = uid
    forecast["level"] = level

    for col in ["Store_ID", "Product_ID"]:
        if col in data.columns:
            forecast[col] = data[col].iloc[0]

    forecast["origin"] = origin
    forecast["forecast_origin"] = origin
    forecast["lead_time"] = (
        forecast["Date"] - origin
    ).dt.days

    forecast["block"] = (
        (forecast["lead_time"] - 1) // 30
    )

    forecast["block_lead_time"] = (
        (forecast["lead_time"] - 1) % 30 + 1
    )

    forecast["split"] = "val"
    forecast["model"] = "prophet"
    forecast["variant"] = "smoke_norefit_calendar_only"
    forecast["fallback"] = fallback
    forecast["actual_model"] = (
        "seasonal_naive" if fallback else "prophet"
    )

    forecast["forecast_horizon"] = len(dates)
    forecast["conditional"] = False

    actual = data.loc[
        data["ds"].isin(dates),
        ["ds", "y", "y_raw"],
    ].rename(columns={
        "ds": "Date",
        "y": "y_clean",
    })

    scored = forecast.merge(
        actual,
        on="Date",
        validate="one_to_one",
    )

    assert len(scored) == len(dates)
    assert scored["Date"].is_unique
    assert np.isfinite(scored["pred"]).all()
    assert scored["pred"].ge(0).all()

    if not fallback:
        assert scored["pred_lo"].le(scored["pred"]).all()
        assert scored["pred_hi"].ge(scored["pred"]).all()

    metrics = report(
        scored, y="y_raw", p="pred"
    )

    coverage = (
        float(scored["y_raw"].between(
            scored["pred_lo"],
            scored["pred_hi"],
        ).mean())
        if not fallback else np.nan
    )

    diagnostics = {
        "unique_id": uid,
        "level": level,
        "training_rows": len(history),
        "forecast_rows": len(scored),
        "fit_end": str(origin.date()),
        "yearly_seasonality": params["yearly_seasonality"],
        "fallback": fallback,
        "actual_model": (
            "seasonal_naive" if fallback else "prophet"
        ),
        "fit_seconds": model.fit_seconds,
        "predict_seconds": model.predict_seconds,
        "elapsed_seconds": elapsed,
        "n_changepoints": model.n_changepoints,
        "n_active_changepoints": model.n_active_changepoints,
        "negative_predictions": model.negative_predictions,
        "interval_adjustments": model.interval_adjustments,
        "interval_coverage": coverage,
        **metrics,
    }

    return scored, diagnostics, error


def main(workers=2):
    root = PROCESSED_DIR / "prophet"

    origin = pd.Timestamp(CFG["split"]["train_end"])
    start = pd.Timestamp(CFG["split"]["val_start"])
    end = pd.Timestamp(CFG["split"]["val_end"])

    dates = pd.date_range(start, end, freq="D")

    assert len(dates) == 120
    assert start == origin + pd.Timedelta(days=1)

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

    assert levels["unique_id"].nunique() == 44
    assert selected["unique_id"].nunique() == 40

    data = pd.concat(
        [levels, selected],
        ignore_index=True,
    )

    assert data["ds"].max() == end
    assert not data["split"].eq("test").any()

    assert not data.duplicated(
        ["level", "unique_id", "ds"]
    ).any()

    groups = [
        group.copy()
        for _, group in data.groupby(
            ["level", "unique_id"],
            sort=True,
        )
    ]

    assert len(groups) == 84

    print("\n===== BATCH TRAINING CONFIGURATION =====")
    print("Aggregate series: 44")
    print("Individual series: 40")
    print(f"Total fits: {len(groups)}")
    print(f"Training cutoff: {origin.date()}")
    print(f"Forecast period: {start.date()} to {end.date()}")
    print(f"Parallel workers: {workers}")
    print("Future external regressors: None")
    print("Protocol: fixed-origin, no-refit smoke test")

    started = time.perf_counter()

    results = Parallel(
        n_jobs=workers,
        backend="loky",
        verbose=10,
    )(
        delayed(run_one)(
            group, holidays, origin, dates
        )
        for group in groups
    )

    wall_seconds = time.perf_counter() - started

    forecasts = pd.concat(
        [item[0] for item in results],
        ignore_index=True,
    )

    diagnostics = pd.DataFrame(
        [item[1] for item in results]
    )

    errors = pd.DataFrame(
        [item[2] for item in results if item[2] is not None],
        columns=[
            "unique_id", "level", "origin",
            "stage", "error_type", "error",
        ],
    )

    assert len(forecasts) == 10080
    assert len(diagnostics) == 84

    assert not forecasts.duplicated(
        ["level", "unique_id", "Date"]
    ).any()

    assert forecasts.groupby(
        ["level", "unique_id"]
    ).size().eq(120).all()

    assert forecasts["forecast_origin"].eq(origin).all()

    assert forecasts["lead_time"].between(1, 120).all()

    assert forecasts["split"].eq("val").all()

    valid = forecasts["fallback"].eq(0)

    assert np.isfinite(
        forecasts.loc[
            valid, ["pred", "pred_lo", "pred_hi"]
        ].to_numpy()
    ).all()

    assert forecasts.loc[
        valid, "pred_lo"
    ].le(forecasts.loc[valid, "pred"]).all()

    assert forecasts.loc[
        valid, "pred_hi"
    ].ge(forecasts.loc[valid, "pred"]).all()

    fallback_count = int(diagnostics["fallback"].sum())

    assert fallback_count == len(errors)

    records = []

    for level, group in forecasts.groupby("level"):
        metrics = report(
            group, y="y_raw", p="pred"
        )

        genuine = group.loc[
            group["fallback"].eq(0)
        ]

        coverage = (
            float(genuine["y_raw"].between(
                genuine["pred_lo"],
                genuine["pred_hi"],
            ).mean())
            if not genuine.empty else np.nan
        )

        records.append({
            "level": level,
            "model": "prophet_with_flagged_fallback",
            "variant": "smoke_norefit_calendar_only",
            "series_count": group["unique_id"].nunique(),
            "fallback_rows": int(group["fallback"].sum()),
            "interval_coverage": coverage,
            **metrics,
        })

    metrics_table = pd.DataFrame(records)

    forecast_dir = (
        PROCESSED_DIR / "forecasts" / "prophet"
    )

    forecast_dir.mkdir(
        parents=True, exist_ok=True
    )

    forecasts.to_parquet(
        forecast_dir / "smoke_norefit_val.parquet",
        index=False,
        compression="zstd",
    )

    diagnostics.to_csv(
        REPORTS_DIR / "prophet_smoke_series.csv",
        index=False,
    )

    metrics_table.to_csv(
        REPORTS_DIR / "prophet_smoke_metrics.csv",
        index=False,
    )

    errors.to_csv(
        REPORTS_DIR / "prophet_smoke_errors.csv",
        index=False,
    )

    print("\n===== SMOKE EXPERIMENT METRICS =====")

    display = metrics_table.copy()

    display["WMAPE_pct"] = display["WMAPE"] * 100

    display["coverage_pct"] = (
        display["interval_coverage"] * 100
    )

    print(display[[
        "level", "series_count", "WMAPE_pct",
        "MAE", "RMSE", "Bias", "coverage_pct",
        "fallback_rows", "n",
    ]].to_string(index=False))

    print("\n===== TRAINING DIAGNOSTICS =====")

    print(
        diagnostics.groupby("level")[
            ["fit_seconds", "predict_seconds"]
        ].agg(["mean", "max"]).to_string()
    )

    print("\n===== FAILURES =====")

    print(f"Successful Prophet forecasts: {84 - fallback_count}/84")
    print(f"Fallback series: {fallback_count}/84")
    print(f"Fallback share: {fallback_count / 84:.2%}")

    if not errors.empty:
        print(errors.to_string(index=False))

    print("\n===== RUNTIME ESTIMATE =====")

    estimated_serial = float(
        diagnostics["elapsed_seconds"].sum() * 4
    )

    estimated_parallel = wall_seconds * 4

    print(f"Smoke wall time: {wall_seconds:.2f}s")
    print(f"Mean fit time: {diagnostics['fit_seconds'].mean():.3f}s")
    print(f"336-fit serial estimate: {estimated_serial / 60:.2f} min")
    print(f"336-fit parallel estimate: {estimated_parallel / 60:.2f} min")

    summary = {
        "status": "smoke_completed",
        "protocol": "fixed_origin_no_refit",
        "origin": str(origin.date()),
        "aggregate_series": 44,
        "individual_series": 40,
        "attempted_fits": 84,
        "successful_prophet_forecasts": 84 - fallback_count,
        "fallback_series": fallback_count,
        "fallback_share": fallback_count / 84,
        "forecast_rows": len(forecasts),
        "workers": workers,
        "wall_seconds": wall_seconds,
        "estimated_336_fit_serial_seconds": estimated_serial,
        "estimated_336_fit_parallel_seconds": estimated_parallel,
        "future_regressors": [],
        "test_targets_loaded": False,
        "production_model": False,
    }

    (REPORTS_DIR / "prophet_smoke_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n===== EXPERIMENT LOGGING =====")

    for row in records:
        level = row["level"]

        timing = diagnostics.loc[
            diagnostics["level"].eq(level)
        ]

        log_experiment(
            model="prophet",
            variant=f"smoke_norefit_{level}",
            params={
                "yearly_order": 10 if level != "series" else 5,
                "short_history_yearly_disabled": level == "series",
                "regressors": [],
                "interval_width": 0.8,
                "uncertainty_samples": 500,
                "workers": workers,
            },
            metrics=row,
            split="val",
            feature_set="calendar_only",
            horizon_or_bucket="1-120",
            train_seconds=float(timing["fit_seconds"].sum()),
            predict_seconds=float(timing["predict_seconds"].sum()),
            seed=42,
            notes=(
                "Fixed-origin smoke test; not rolling comparison. "
                f"Fallback rows={row['fallback_rows']}"
            ),
        )

    print("[PASS] Five smoke experiment records logged")

    print("\n===== FINAL SUMMARY =====")
    print(json.dumps(summary, indent=2))

    print("\nALL TASK 5 BATCH DATA CHECKS PASSED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        choices=[1, 2, 4],
    )

    args = parser.parse_args()

    main(workers=args.workers)
