"""Validation-only mini-grid for Prophet."""

import json
import time
from itertools import product

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, REPORTS_DIR
from src.evaluation.tracking import log_experiment
from src.models.prophet_tuning import (
    BASE_PARAMS,
    VARIANTS,
    evaluate,
    rank_variants,
)


def build_grid(structural_variant):
    base = VARIANTS[structural_variant]

    if base["conditional"]:
        raise ValueError("Conditional variant cannot enter primary grid")

    grid = {}

    for cps, sps, hps in product(
        [0.01, 0.05, 0.1, 0.5],
        [1, 10],
        [1, 10],
    ):
        name = f"cps{cps:g}_sps{sps}_hps{hps}"

        grid[name] = {
            **base,
            "params": {
                **base["params"],
                "changepoint_prior_scale": cps,
                "seasonality_prior_scale": sps,
                "holidays_prior_scale": hps,
            },
        }

    return grid


def choose_grid_winner(ranking, grid, tolerance=0.01):
    if not np.isfinite(ranking["selection_score"]).all():
        raise ValueError("Nonfinite selection scores")

    best = ranking["selection_score"].min()

    eligible = ranking.loc[
        ranking["selection_score"].le(
            best * (1 + tolerance)
        )
    ].copy()

    for parameter in [
        "changepoint_prior_scale",
        "seasonality_prior_scale",
        "holidays_prior_scale",
    ]:
        eligible[parameter] = eligible["variant"].map(
            lambda name: grid[name]["params"][parameter]
        )

    # Prefer stronger regularization within 1% of the best.
    eligible = eligible.sort_values([
        "changepoint_prior_scale",
        "seasonality_prior_scale",
        "holidays_prior_scale",
        "selection_score",
        "MAE",
        "abs_bias",
        "variant",
    ])

    return eligible["variant"].iloc[0]


def main():
    root = PROCESSED_DIR / "prophet"

    structural = json.loads(
        (
            REPORTS_DIR
            / "prophet_structural_summary.json"
        ).read_text(encoding="utf-8")
    )

    structural_winner = structural["primary_winner"]

    grid = build_grid(structural_winner)

    assert len(grid) == 16

    data = pd.read_parquet(
        root / "levels_cohort.parquet",
        filters=[
            ("ds", "<=", pd.Timestamp("2015-09-18"))
        ],
    )

    data = data.loc[
        data["level"].isin(["total", "category"])
    ].copy()

    holidays = pd.read_parquet(
        root / "holidays_normalized.parquet"
    )

    assert not data["split"].eq("test").any()
    assert data["unique_id"].nunique() == 4
    assert data["level"].eq("total").any()

    print("===== PROPHET MINI-GRID =====")
    print("Structural winner:", structural_winner)
    print("Configurations:", len(grid))
    print("Series:", data["unique_id"].nunique())
    print("Validation origins: 4")
    print("Expected fits: 256")

    started = time.perf_counter()

    forecasts, diagnostics, metrics = evaluate(
        data,
        grid,
        holidays,
        workers=2,
    )

    elapsed = time.perf_counter() - started

    assert len(diagnostics) == 256
    assert len(forecasts) == 7680
    assert len(metrics) == 32
    assert not forecasts["conditional"].any()
    assert forecasts["fallback"].eq(0).all()

    ranking = rank_variants(metrics)

    winner = choose_grid_winner(ranking, grid)

    raw_winner = ranking.iloc[0]["variant"]

    reference = "cps0.05_sps10_hps10"

    reference_score = float(
        ranking.loc[
            ranking["variant"].eq(reference),
            "selection_score",
        ].iloc[0]
    )

    winner_score = float(
        ranking.loc[
            ranking["variant"].eq(winner),
            "selection_score",
        ].iloc[0]
    )

    ranking["selection_score_pct"] = (
        ranking["selection_score"] * 100
    )

    ranking["selected"] = ranking["variant"].eq(winner)

    ranking["improvement_vs_reference_pct"] = (
        1 - ranking["selection_score"] / reference_score
    ) * 100

    for parameter in [
        "changepoint_prior_scale",
        "seasonality_prior_scale",
        "holidays_prior_scale",
    ]:
        ranking[parameter] = ranking["variant"].map(
            lambda name: grid[name]["params"][parameter]
        )

    # Reproduce V8b on the exact grid population.
    old = pd.read_parquet(
        PROCESSED_DIR / "forecasts" / "prophet"
        / "structural_variants_val.parquet"
    )

    old = old.loc[
        old["variant"].eq(structural_winner)
        & old["level"].isin(["total", "category"])
    ]

    current = forecasts.loc[
        forecasts["variant"].eq(reference)
    ]

    keys = ["Date", "level", "unique_id"]

    matched = current.merge(
        old[keys + ["pred", "y_raw"]].rename(
            columns={
                "pred": "reference_pred",
                "y_raw": "reference_raw",
            }
        ),
        on=keys,
        validate="one_to_one",
    )

    assert len(matched) == 480

    np.testing.assert_allclose(
        matched["y_raw"],
        matched["reference_raw"],
    )

    np.testing.assert_allclose(
        matched["pred"],
        matched["reference_pred"],
        rtol=1e-6,
        atol=1e-5,
    )

    print("[PASS] Structural reference reproduced")

    out = PROCESSED_DIR / "forecasts" / "prophet"

    forecasts.to_parquet(
        out / "mini_grid_val.parquet",
        index=False,
        compression="zstd",
    )

    diagnostics.to_csv(
        REPORTS_DIR / "prophet_grid_diagnostics.csv",
        index=False,
    )

    metrics.to_csv(
        REPORTS_DIR / "prophet_grid_metrics.csv",
        index=False,
    )

    ranking.to_csv(
        REPORTS_DIR / "prophet_grid_ranking.csv",
        index=False,
    )

    print("\n===== GRID WMAPE BY LEVEL (%) =====")

    print(
        (
            metrics.pivot(
                index="variant",
                columns="level",
                values="WMAPE",
            ) * 100
        ).round(4).to_string()
    )

    print("\n===== GRID RANKING =====")

    print(ranking[[
        "variant",
        "selection_score_pct",
        "MAE",
        "abs_bias",
        "improvement_vs_reference_pct",
        "selected",
    ]].to_string(index=False))

    for row in metrics.to_dict("records"):
        variant = row["variant"]
        level = row["level"]

        timing = diagnostics.loc[
            diagnostics["variant"].eq(variant)
            & diagnostics["level"].eq(level)
        ]

        log_experiment(
            model="prophet",
            variant=f"grid_{variant}_{level}",
            params={
                **BASE_PARAMS,
                **grid[variant]["params"],
                "regressors": grid[variant]["regressors"],
                "holidays": grid[variant]["holidays"],
                "conditional": False,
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
                "Mini-grid; total and category only; "
                "four rolling validation origins"
            ),
        )

    summary = {
        "status": "mini_grid_completed",
        "structural_variant": structural_winner,
        "configurations": len(grid),
        "model_fits": len(diagnostics),
        "forecast_rows": len(forecasts),
        "experiment_records": len(metrics),
        "raw_best_variant": raw_winner,
        "selected_variant": winner,
        "selected_settings": grid[winner],
        "selected_full_params": {
            **BASE_PARAMS,
            **grid[winner]["params"],
        },
        "reference_variant": reference,
        "reference_selection_score": reference_score,
        "selected_selection_score": winner_score,
        "relative_improvement_pct": (
            1 - winner_score / reference_score
        ) * 100,
        "selection_metric": "mean_total_category_WMAPE",
        "regularization_tolerance": 0.01,
        "wall_seconds": elapsed,
        "test_targets_loaded": False,
        "all_levels_confirmation_pending": True,
        "configuration_frozen": False,
    }

    (
        REPORTS_DIR / "prophet_grid_summary.json"
    ).write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n===== FINAL GRID SUMMARY =====")
    print(json.dumps(summary, indent=2))

    print("ALL MINI-GRID CHECKS PASSED")


if __name__ == "__main__":
    main()
