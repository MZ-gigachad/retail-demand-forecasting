"""Validation-only Prophet structural tuning."""

import json
import logging
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from prophet import Prophet

from src.config import PROCESSED_DIR, REPORTS_DIR
from src.evaluation.backtest import score, split_blocks
from src.evaluation.tracking import log_experiment

VARIANTS = {
    "V1": {
        "params": {},
        "regressors": ["promotion", "price_ratio"],
        "holidays": True,
        "conditional": True,
    },
    "V2": {
        "params": {},
        "regressors": ["promotion", "price_ratio", "n_active"],
        "holidays": True,
        "conditional": True,
    },
    "V3": {
        "params": {},
        "regressors": ["festival_window"],
        "holidays": False,
        "conditional": False,
    },
    "V4": {
        "params": {"seasonality_mode": "multiplicative"},
        "regressors": [],
        "holidays": True,
        "conditional": False,
    },
    "V5": {
        "params": {"yearly_seasonality": False},
        "regressors": [],
        "holidays": True,
        "conditional": False,
    },
    "V6": {
        "params": {},
        "regressors": [],
        "holidays": True,
        "conditional": False,
    },
    "V7": {
        "params": {"changepoint_range": 0.9},
        "regressors": [],
        "holidays": True,
        "conditional": False,
    },
    "V8a": {
        "params": {"yearly_seasonality": 5},
        "regressors": [],
        "holidays": True,
        "conditional": False,
    },
    "V8b": {
        "params": {"yearly_seasonality": 15},
        "regressors": [],
        "holidays": True,
        "conditional": False,
    },
}


BASE_PARAMS = {
    "growth": "linear",
    "weekly_seasonality": True,
    "yearly_seasonality": 10,
    "daily_seasonality": False,
    "seasonality_mode": "additive",
    "changepoint_prior_scale": 0.05,
    "changepoint_range": 0.8,
    "seasonality_prior_scale": 10,
    "holidays_prior_scale": 10,
    "interval_width": 0.9,
    "uncertainty_samples": 0,
}


def festival_dates(holidays):
    dates = set()

    for row in holidays.itertuples():
        if row.lower_window == 0 and row.upper_window == 0:
            continue

        dates.update(pd.date_range(
            row.ds + pd.Timedelta(days=int(row.lower_window)),
            row.ds + pd.Timedelta(days=int(row.upper_window)),
        ))

    return dates


def active_regressors(history, regressors):
    return [
        col for col in regressors
        if history[col].nunique() > 1
    ]


def select_winner(table, tolerance=0.01):
    eligible = table.loc[
        ~table["conditional"]
    ].copy()

    if eligible.empty:
        raise ValueError("No eligible primary variants")

    best = eligible["selection_score"].min()

    baseline = eligible.loc[
        eligible["variant"].eq("V6")
    ]

    if (
        len(baseline)
        and baseline["selection_score"].iloc[0]
        <= best * (1 + tolerance)
    ):
        return "V6"

    return eligible.sort_values([
        "selection_score", "MAE", "abs_bias", "variant"
    ])["variant"].iloc[0]


def run_fit(data, block, variant, spec, holidays):
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    logging.getLogger("prophet").setLevel(logging.WARNING)

    uid = data["unique_id"].iloc[0]
    level = data["level"].iloc[0]

    origin = block["origin"]

    history = data.loc[
        data["ds"].le(origin)
    ].sort_values("ds")

    future = data.loc[
        data["ds"].between(block["start"], block["end"])
    ].sort_values("ds")

    assert history["ds"].max() == origin
    assert len(future) == 30
    assert future["ds"].is_unique
    assert future["ds"].min() > origin

    regressors = active_regressors(
        history, spec["regressors"]
    )

    params = {
        **BASE_PARAMS,
        **spec["params"],
    }

    if level == "series" and params["yearly_seasonality"]:
        span = (
            history["ds"].max() - history["ds"].min()
        ).days + 1

        if span < 730:
            params["yearly_seasonality"] = False
        elif "yearly_seasonality" not in spec["params"]:
            params["yearly_seasonality"] = 5

    train = history[["ds", "y"] + regressors].copy()
    predict_input = future[["ds"] + regressors].copy()

    assert "y" not in predict_input

    if not np.isfinite(
        train[["y"] + regressors].to_numpy(dtype=float)
    ).all():
        raise ValueError("Nonfinite training values")

    model = Prophet(
        **params,
        holidays=holidays if spec["holidays"] else None,
    )

    for regressor in regressors:
        model.add_regressor(regressor)

    np.random.seed(42)

    start = time.perf_counter()

    model.fit(train, seed=42)

    fit_seconds = time.perf_counter() - start

    start = time.perf_counter()

    prediction = model.predict(predict_input)

    predict_seconds = time.perf_counter() - start

    pred = prediction["yhat"].to_numpy()

    assert np.isfinite(pred).all()

    result = pd.DataFrame({
        "Date": future["ds"].to_numpy(),
        "unique_id": uid,
        "level": level,
        "origin": origin,
        "forecast_origin": origin,
        "block": block["block"],
        "lead_time": np.arange(1, 31),
        "split": "val",
        "model": "prophet",
        "variant": variant,
        "conditional": spec["conditional"],
        "fallback": 0,
        "pred": np.maximum(pred, 0),
        "y_raw": future["y_raw"].to_numpy(),
        "y_clean": future["y"].to_numpy(),
    })

    diagnostics = {
        "variant": variant,
        "level": level,
        "unique_id": uid,
        "block": block["block"],
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "regressors": json.dumps(regressors),
        "negative_predictions": int((pred < 0).sum()),
    }

    return result, diagnostics


def evaluate(data, variants, holidays, workers=2):
    groups = [
        group.copy()
        for _, group in data.groupby(
            ["level", "unique_id"], sort=True
        )
    ]

    blocks = split_blocks("val")

    jobs = [
        (group, block, name, spec)
        for name, spec in variants.items()
        for group in groups
        for block in blocks
    ]

    print("Configurations:", len(variants))
    print("Series:", len(groups))
    print("Model fits:", len(jobs))
    print("Workers:", workers)

    results = Parallel(
        n_jobs=workers,
        backend="loky",
        verbose=10,
    )(
        delayed(run_fit)(
            group, block, name, spec, holidays
        )
        for group, block, name, spec in jobs
    )

    forecasts = pd.concat(
        [item[0] for item in results],
        ignore_index=True,
    )

    diagnostics = pd.DataFrame(
        [item[1] for item in results]
    )

    assert len(forecasts) == len(jobs) * 30

    assert forecasts["split"].eq("val").all()

    assert not forecasts.duplicated([
        "variant", "level", "unique_id", "Date"
    ]).any()

    assert forecasts.groupby([
        "variant", "level", "unique_id"
    ]).size().eq(120).all()

    metrics = []

    for (variant, level), group in forecasts.groupby(
        ["variant", "level"]
    ):
        metrics.append({
            "variant": variant,
            "level": level,
            "conditional": bool(group["conditional"].iloc[0]),
            **score(group, target="y_raw"),
        })

    return forecasts, diagnostics, pd.DataFrame(metrics)


def rank_variants(metrics):
    ranking = metrics.groupby(
        ["variant", "conditional"], as_index=False
    ).agg(
        selection_score=("WMAPE", "mean"),
        MAE=("MAE", "mean"),
    )

    bias = metrics.assign(
        abs_bias=metrics["Bias"].abs()
    ).groupby("variant")["abs_bias"].mean()

    ranking["abs_bias"] = ranking["variant"].map(bias)

    return ranking.sort_values("selection_score")


def main():
    root = PROCESSED_DIR / "prophet"

    data = pd.read_parquet(
        root / "levels_cohort.parquet",
        filters=[
            ("ds", "<=", pd.Timestamp("2015-09-18"))
        ],
    )

    holidays = pd.read_parquet(
        root / "holidays_normalized.parquet"
    )

    assert not data["split"].eq("test").any()
    assert data["unique_id"].nunique() == 44

    data["festival_window"] = data["ds"].isin(
        festival_dates(holidays)
    ).astype(int)

    print("===== STRUCTURAL VARIANT COMPARISON =====")

    start = time.perf_counter()

    forecasts, diagnostics, metrics = evaluate(
        data, VARIANTS, holidays, workers=2
    )

    elapsed = time.perf_counter() - start

    ranking = rank_variants(metrics)

    winner = select_winner(ranking)

    output = (
        PROCESSED_DIR / "forecasts" / "prophet"
    )

    output.mkdir(parents=True, exist_ok=True)

    forecasts.to_parquet(
        output / "structural_variants_val.parquet",
        index=False,
    )

    metrics.to_csv(
        REPORTS_DIR / "prophet_structural_metrics.csv",
        index=False,
    )

    diagnostics.to_csv(
        REPORTS_DIR / "prophet_structural_diagnostics.csv",
        index=False,
    )

    ranking.to_csv(
        REPORTS_DIR / "prophet_structural_ranking.csv",
        index=False,
    )

    print("\n===== WMAPE BY LEVEL (%) =====")

    print(
        (
            metrics.pivot(
                index="variant",
                columns="level",
                values="WMAPE",
            ) * 100
        ).round(4).to_string()
    )

    print("\n===== STRUCTURAL RANKING =====")
    print(ranking.to_string(index=False))

    for row in metrics.to_dict("records"):
        variant = row["variant"]
        level = row["level"]

        timing = diagnostics.loc[
            diagnostics["variant"].eq(variant)
            & diagnostics["level"].eq(level)
        ]

        log_experiment(
            model="prophet",
            variant=f"structural_{variant}_{level}",
            params={
                **BASE_PARAMS,
                **VARIANTS[variant]["params"],
                "regressors": VARIANTS[variant]["regressors"],
                "holidays": VARIANTS[variant]["holidays"],
                "conditional": row["conditional"],
            },
            metrics=row,
            split="val",
            feature_set=(
                "conditional_realized"
                if row["conditional"]
                else "calendar_only"
            ),
            horizon_or_bucket="1-30",
            train_seconds=timing["fit_seconds"].sum(),
            predict_seconds=timing["predict_seconds"].sum(),
            seed=42,
            notes="Structural tuning; four rolling origins",
        )

    summary = {
        "status": "structural_comparison_completed",
        "configurations": len(VARIANTS),
        "aggregate_series": 44,
        "model_fits": len(diagnostics),
        "forecast_rows": len(forecasts),
        "experiment_records": len(metrics),
        "primary_winner": winner,
        "winner_settings": VARIANTS[winner],
        "selection_metric": "equal_weight_mean_level_WMAPE",
        "baseline_relative_tolerance": 0.01,
        "conditional_variants": ["V1", "V2"],
        "wall_seconds": elapsed,
        "test_targets_loaded": False,
        "configuration_frozen": False,
    }

    (REPORTS_DIR / "prophet_structural_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n===== FINAL SUMMARY =====")
    print(json.dumps(summary, indent=2))

    print("ALL STRUCTURAL TUNING CHECKS PASSED")


if __name__ == "__main__":
    main()
