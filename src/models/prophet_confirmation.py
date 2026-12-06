"""Confirm Prophet grid candidates on all validation series."""

import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.config import CFG, PROCESSED_DIR, REPORTS_DIR
from src.evaluation.backtest import split_blocks
from src.evaluation.tracking import log_experiment
from src.models.prophet_model import ProphetForecaster

CANDIDATES = {
    "original_v8b": {
        "changepoint_prior_scale": 0.05,
        "seasonality_prior_scale": 10,
        "holidays_prior_scale": 10,
    },
    "raw_grid_winner": {
        "changepoint_prior_scale": 0.05,
        "seasonality_prior_scale": 1,
        "holidays_prior_scale": 10,
    },
    "regularized_grid_winner": {
        "changepoint_prior_scale": 0.01,
        "seasonality_prior_scale": 1,
        "holidays_prior_scale": 1,
    },
}


def candidate_params(name, level, history):
    span = (
        history["ds"].max() - history["ds"].min()
    ).days + 1

    yearly = 15

    if level == "series":
        yearly = 5 if span >= 730 else False

    return {
        "growth": "linear",
        "weekly_seasonality": True,
        "yearly_seasonality": yearly,
        "daily_seasonality": False,
        "seasonality_mode": "additive",
        "changepoint_range": 0.8,
        "interval_width": 0.9,
        "uncertainty_samples": 300,
        **CANDIDATES[name],
    }


def run_one(name, data, block, holidays):
    import logging

    logging.getLogger("cmdstanpy").setLevel(
        logging.WARNING
    )
    logging.getLogger("prophet").setLevel(
        logging.WARNING
    )

    data = data.sort_values("ds").reset_index(drop=True)

    uid = data["unique_id"].iloc[0]
    level = data["level"].iloc[0]

    history = data.loc[
        data["ds"].le(block["origin"]),
        ["ds", "y"],
    ].copy()

    future = data.loc[
        data["ds"].between(
            block["start"], block["end"]
        ),
        ["ds", "y_raw", "y"],
    ].copy()

    assert len(future) == 30
    assert history["ds"].max() == block["origin"]
    assert not data["split"].eq("test").any()

    params = candidate_params(
        name, level, history
    )

    model = ProphetForecaster(
        params=params,
        holidays=holidays,
        regressors=[],
        variant=name,
        seed=42,
    )

    model.fit(
        history,
        origin=block["origin"],
    )

    forecast = model.predict(future[["ds"]])

    result = forecast[
        ["ds", "pred", "pred_lo", "pred_hi"]
    ].merge(
        future.rename(columns={"y": "y_clean"}),
        on="ds",
        validate="one_to_one",
    ).rename(columns={"ds": "Date"})

    result["unique_id"] = uid
    result["level"] = level
    result["variant"] = name
    result["model"] = "prophet"
    result["actual_model"] = "prophet"
    result["split"] = "val"
    result["origin"] = block["origin"]
    result["forecast_origin"] = block["origin"]
    result["block"] = block["block"]
    result["lead_time"] = (
        result["Date"] - result["origin"]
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
    result["fallback"] = 0
    result["conditional"] = False

    for col in ["Store_ID", "Product_ID", "Category"]:
        if col in data.columns:
            result[col] = data[col].iloc[0]

    diagnostics = {
        "variant": name,
        "unique_id": uid,
        "level": level,
        "block": block["block"],
        "fit_seconds": model.fit_seconds,
        "predict_seconds": model.predict_seconds,
        "yearly_seasonality": str(
            params["yearly_seasonality"]
        ),
    }

    return result, diagnostics


def calculate_metrics(frame):
    y = frame["y_raw"].to_numpy(dtype=float)
    p = frame["pred"].to_numpy(dtype=float)

    if not np.isfinite(y).all():
        raise ValueError("Invalid actual values")

    if not np.isfinite(p).all():
        raise ValueError("Invalid predictions")

    error = p - y
    denominator = np.abs(y).sum()

    if denominator <= 0:
        raise ValueError("Undefined WMAPE")

    nonzero = y != 0

    return {
        "WMAPE": float(
            np.abs(error).sum() / denominator
        ),
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        "Bias": float(error.mean()),
        "MAPE_nonzero": float(
            np.mean(
                np.abs(error[nonzero] / y[nonzero])
            ) * 100
        ),
        "coverage_pct": float(
            (
                frame["y_raw"].ge(frame["pred_lo"])
                & frame["y_raw"].le(frame["pred_hi"])
            ).mean() * 100
        ),
        "mean_interval_width": float(
            (frame["pred_hi"] - frame["pred_lo"]).mean()
        ),
        "n": len(frame),
        "zero_share": float((y == 0).mean()),
    }


def rank_candidates(metrics):
    rows = []

    for variant, group in metrics.groupby("variant"):
        agg = group.loc[group["level"].ne("series")]
        series = group.loc[group["level"].eq("series")]

        assert len(agg) == 4
        assert len(series) == 1

        rows.append({
            "variant": variant,
            "aggregate_WMAPE": agg["WMAPE"].mean(),
            "aggregate_MAE": agg["MAE"].mean(),
            "aggregate_abs_bias": agg["Bias"].abs().mean(),
            "series_WMAPE": series["WMAPE"].iloc[0],
            "series_MAE": series["MAE"].iloc[0],
            "series_abs_bias": abs(
                series["Bias"].iloc[0]
            ),
        })

    return pd.DataFrame(rows)


def main():
    root = PROCESSED_DIR / "prophet"
    out = PROCESSED_DIR / "forecasts" / "prophet"

    out.mkdir(parents=True, exist_ok=True)

    val_end = pd.Timestamp(CFG["split"]["val_end"])

    aggregate = pd.read_parquet(
        root / "levels_cohort.parquet",
        filters=[("ds", "<=", val_end)],
    )

    individual = pd.read_parquet(
        root / "series_selected_cohort.parquet",
        filters=[("ds", "<=", val_end)],
    )

    data = pd.concat(
        [aggregate, individual],
        ignore_index=True,
    )

    holidays = pd.read_parquet(
        root / "holidays_normalized.parquet"
    )

    assert aggregate["unique_id"].nunique() == 44
    assert individual["unique_id"].nunique() == 40
    assert not data["split"].eq("test").any()

    groups = [
        group.copy()
        for _, group in data.groupby(
            ["level", "unique_id"]
        )
    ]

    blocks = split_blocks("val")

    assert len(groups) == 84
    assert len(blocks) == 4

    print("===== ALL-SERIES CONFIRMATION =====")
    print("Candidates:", len(CANDIDATES))
    print("Series:", len(groups))
    print("Blocks:", len(blocks))
    print("Expected fits: 1008")
    print("Workers: 2")

    started = time.perf_counter()

    all_forecasts = []
    all_diagnostics = []

    for name in CANDIDATES:
        print("\n===== CANDIDATE:", name, "=====")

        results = Parallel(
            n_jobs=2,
            backend="loky",
            verbose=10,
        )(
            delayed(run_one)(
                name, group, block, holidays
            )
            for block in blocks
            for group in groups
        )

        forecasts = pd.concat(
            [result[0] for result in results],
            ignore_index=True,
        )

        diagnostics = pd.DataFrame(
            [result[1] for result in results]
        )

        assert len(forecasts) == 10080
        assert len(diagnostics) == 336

        forecasts.to_parquet(
            out / f"confirmation_{name}_val.parquet",
            index=False,
            compression="zstd",
        )

        diagnostics.to_csv(
            REPORTS_DIR
            / f"prophet_confirmation_{name}_fits.csv",
            index=False,
        )

        all_forecasts.append(forecasts)
        all_diagnostics.append(diagnostics)

        print("[PASS]", name, "completed")

    forecasts = pd.concat(
        all_forecasts,
        ignore_index=True,
    )

    diagnostics = pd.concat(
        all_diagnostics,
        ignore_index=True,
    )

    assert len(forecasts) == 30240
    assert len(diagnostics) == 1008

    keys = [
        "variant", "level", "unique_id", "Date"
    ]

    assert not forecasts.duplicated(keys).any()
    assert forecasts["split"].eq("val").all()
    assert forecasts["fallback"].eq(0).all()

    assert np.isfinite(
        forecasts[["pred", "pred_lo", "pred_hi"]]
    ).all().all()

    assert forecasts["pred_lo"].ge(0).all()

    assert forecasts["pred_lo"].le(
        forecasts["pred"]
    ).all()

    assert forecasts["pred"].le(
        forecasts["pred_hi"]
    ).all()

    rows = []

    for (variant, level), group in forecasts.groupby(
        ["variant", "level"]
    ):
        rows.append({
            "variant": variant,
            "level": level,
            **calculate_metrics(group),
        })

    metrics = pd.DataFrame(rows)

    assert len(metrics) == 15

    ranking = rank_candidates(metrics)

    aggregate_rank = ranking.sort_values([
        "aggregate_WMAPE",
        "aggregate_MAE",
        "aggregate_abs_bias",
    ])

    series_rank = ranking.sort_values([
        "series_WMAPE",
        "series_MAE",
        "series_abs_bias",
    ])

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

    print("\n===== AGGREGATE RANKING =====")
    print(aggregate_rank.to_string(index=False))

    print("\n===== INDIVIDUAL SERIES RANKING =====")
    print(series_rank.to_string(index=False))

    print("\n===== 90% INTERVAL COVERAGE =====")

    print(
        metrics.pivot(
            index="variant",
            columns="level",
            values="coverage_pct",
        ).round(3).to_string()
    )

    forecasts.to_parquet(
        out / "confirmation_all_val.parquet",
        index=False,
        compression="zstd",
    )

    metrics.to_csv(
        REPORTS_DIR
        / "prophet_confirmation_metrics.csv",
        index=False,
    )

    diagnostics.to_csv(
        REPORTS_DIR
        / "prophet_confirmation_diagnostics.csv",
        index=False,
    )

    ranking.to_csv(
        REPORTS_DIR
        / "prophet_confirmation_ranking.csv",
        index=False,
    )

    for row in metrics.to_dict("records"):
        name = row["variant"]
        level = row["level"]

        timing = diagnostics.loc[
            diagnostics["variant"].eq(name)
            & diagnostics["level"].eq(level)
        ]

        log_experiment(
            model="prophet",
            variant=f"confirmation_{name}_{level}",
            params={
                **CANDIDATES[name],
                "yearly_seasonality": (
                    "5_if_730_days_else_disabled"
                    if level == "series"
                    else 15
                ),
                "interval_width": 0.9,
                "uncertainty_samples": 300,
                "regressors": [],
                "holidays": True,
            },
            metrics=row,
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
                "All-series candidate confirmation; "
                "four rolling origins; no fallback"
            ),
        )

    aggregate_winner = aggregate_rank.iloc[0]["variant"]
    series_winner = series_rank.iloc[0]["variant"]

    summary = {
        "status": "confirmation_completed",
        "candidates": len(CANDIDATES),
        "series": len(groups),
        "model_fits": len(diagnostics),
        "forecast_rows": len(forecasts),
        "experiment_records": len(metrics),
        "aggregate_raw_winner": aggregate_winner,
        "aggregate_winner_params": CANDIDATES[
            aggregate_winner
        ],
        "series_raw_winner": series_winner,
        "series_winner_params": CANDIDATES[
            series_winner
        ],
        "interval_width": 0.9,
        "uncertainty_samples": 300,
        "fallback_rows": 0,
        "test_targets_loaded": False,
        "configuration_frozen": False,
        "wall_seconds": (
            time.perf_counter() - started
        ),
    }

    (
        REPORTS_DIR
        / "prophet_confirmation_summary.json"
    ).write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n===== FINAL SUMMARY =====")
    print(json.dumps(summary, indent=2))

    print("ALL CONFIRMATION CHECKS PASSED")


if __name__ == "__main__":
    main()
