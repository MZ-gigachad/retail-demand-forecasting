
"""Generate horizon-aware baseline datasets and reports."""

import gc
import json
import time

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, REPORTS_DIR
from src.evaluation.baselines import (
    BASELINE_NAMES,
    KEYS,
    SERIES,
    build_baselines,
)
from src.evaluation.metrics import (
    report,
    revenue_weighted_report,
)


def markdown_table(frame):

    columns = list(frame.columns)

    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]

    for row in frame.itertuples(index=False, name=None):

        values = []

        for value in row:

            if pd.isna(value):
                values.append("N/A")

            elif isinstance(value, (float, np.floating)):
                values.append(f"{value:.4f}")

            else:
                values.append(str(value))

        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)


def main():

    started = time.perf_counter()

    out_dir = PROCESSED_DIR / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== LOADING BASELINE INPUTS ===")

    clean = pd.read_parquet(
        PROCESSED_DIR / "clean_sales.parquet",
        columns=KEYS + [
            "Units_Sold",
            "Units_Sold_Raw",
            "Category",
            "Price",
        ],
    )

    common = pd.read_parquet(
        PROCESSED_DIR / "eval_index_all_models.parquet"
    )

    classes = pd.read_parquet(
        PROCESSED_DIR
        / "prophet"
        / "training_series_classes.parquet"
    )[SERIES + ["demand_class"]]

    for frame in [clean, common, classes]:

        for column in SERIES:
            frame[column] = frame[column].astype("string")

    clean["Date"] = pd.to_datetime(clean["Date"])
    common["Date"] = pd.to_datetime(common["Date"])

    assert not clean.duplicated(KEYS).any()
    assert not common.duplicated(KEYS).any()
    assert not classes.duplicated(SERIES).any()

    assert set(common["split"]) == {"val", "test"}

    common = common.sort_values(
        KEYS
    ).reset_index(drop=True)

    expected_counts = {
        str(k): int(v)
        for k, v in common.groupby("split").size().items()
    }

    print(f"Clean observations: {len(clean):,}")
    print(f"Common evaluation rows: {len(common):,}")
    print("Evaluation counts:", expected_counts)

    all_metrics = []
    summaries = []

    for h in [7, 14, 30]:

        horizon_started = time.perf_counter()

        print(f"\n=== HORIZON {h} DAYS ===")

        frame = build_baselines(clean, h)

        scored = common.merge(
            frame,
            on=KEYS,
            how="left",
            validate="one_to_one",
            indicator=True,
        )

        assert scored["_merge"].eq("both").all()

        scored = scored.drop(columns="_merge")

        del frame
        gc.collect()

        scored = scored.rename(columns={
            "Units_Sold": "y_clean",
            "Units_Sold_Raw": "y_raw",
        })

        scored = scored.merge(
            classes,
            on=SERIES,
            how="left",
            validate="many_to_one",
        )

        scored["demand_class"] = (
            scored["demand_class"]
            .astype("string")
            .fillna("cold_start")
        )

        scored = scored.sort_values(
            KEYS
        ).reset_index(drop=True)

        assert len(scored) == len(common)

        pd.testing.assert_frame_equal(
            scored[KEYS + ["split"]],
            common[KEYS + ["split"]],
            check_dtype=False,
        )

        numeric = [
            "y_clean",
            "y_raw",
            "Price",
        ] + BASELINE_NAMES

        assert scored[numeric].notna().all().all()

        assert np.isfinite(
            scored[numeric].to_numpy(dtype=np.float64)
        ).all()

        assert scored[
            ["y_clean", "y_raw"] + BASELINE_NAMES
        ].ge(0).all().all()

        assert scored["Price"].gt(0).all()

        scored["forecast_origin"] = (
            scored["Date"] - pd.Timedelta(days=h)
        )

        scored["horizon"] = h

        columns = KEYS + [
            "split",
            "horizon",
            "forecast_origin",
            "y_clean",
            "y_raw",
            "Category",
            "demand_class",
            "Price",
        ] + BASELINE_NAMES

        output = out_dir / f"h{h}.parquet"

        scored[columns].to_parquet(
            output,
            index=False,
            compression="zstd",
        )

        restored = pd.read_parquet(output)

        pd.testing.assert_frame_equal(
            scored[columns],
            restored,
            check_dtype=False,
        )

        del restored

        print(f"PASS: Saved {output.name}")
        print(f"Rows: {len(scored):,}")
        print(
            "Size:",
            round(output.stat().st_size / 1024**2, 3),
            "MB",
        )

        for split, split_frame in scored.groupby(
            "split", observed=True
        ):

            segments = [
                ("overall", "all", split_frame)
            ]

            for column in [
                "demand_class",
                "Category",
                "Store_ID",
            ]:

                for value, group in split_frame.groupby(
                    column,
                    observed=True,
                    dropna=False,
                ):

                    segments.append(
                        (column, str(value), group)
                    )

            for segment_type, segment, group in segments:

                for baseline in BASELINE_NAMES:

                    metrics = report(
                        group,
                        y="y_raw",
                        p=baseline,
                    )

                    weighted = revenue_weighted_report(
                        group["y_raw"],
                        group[baseline],
                        group["Price"],
                    )

                    row = {
                        "horizon": h,
                        "split": str(split),
                        "segment_type": segment_type,
                        "segment": segment,
                        "baseline": baseline,
                        **metrics,
                        **weighted,
                    }

                    all_metrics.append(row)

                    if segment_type == "overall":

                        print(
                            f"{split:4s} | "
                            f"{baseline:22s} | "
                            f"WMAPE={metrics['WMAPE'] * 100:.2f}% | "
                            f"MAE={metrics['MAE']:.4f} | "
                            f"RMSE={metrics['RMSE']:.4f}"
                        )

        summaries.append({
            "horizon": h,
            "rows": len(scored),
            "split_counts": expected_counts,
            "file": output.name,
            "size_mb": round(
                output.stat().st_size / 1024**2, 3
            ),
            "seconds": round(
                time.perf_counter() - horizon_started, 2
            ),
        })

        del scored
        gc.collect()

    metrics_frame = pd.DataFrame(all_metrics)

    assert not metrics_frame.duplicated([
        "horizon",
        "split",
        "segment_type",
        "segment",
        "baseline",
    ]).any()

    overall = metrics_frame.loc[
        metrics_frame["segment_type"].eq("overall")
    ].copy()

    assert len(overall) == 18

    for row in overall.itertuples(index=False):
        assert row.n == expected_counts[row.split]

    metrics_frame.to_csv(
        out_dir / "metrics.csv",
        index=False,
    )

    display = metrics_frame.copy()

    display["WMAPE_pct"] = display["WMAPE"] * 100

    display["weighted_WMAPE_pct"] = (
        display["weighted_WMAPE"] * 100
    )

    display["zero_share_pct"] = (
        display["zero_share"] * 100
    )

    display_columns = [
        "horizon",
        "split",
        "segment",
        "baseline",
        "n",
        "WMAPE_pct",
        "MAE",
        "RMSE",
        "Bias",
        "MAPE_nonzero",
        "zero_share_pct",
        "weighted_WMAPE_pct",
    ]

    sections = [
        "# Horizon-aware baseline evaluation",
        "",
        "## Evaluation protocol",
        "",
        "- Target: raw recorded sales (y_raw).",
        "- Historical baseline inputs: cleaned sales.",
        "- Forecast horizons: 7, 14 and 30 days.",
        "- Rolling-origin evaluation.",
        "- Shared evaluation index across all horizons.",
        f"- Evaluation observations per horizon: {len(common):,}.",
        "- WMAPE is the primary metric.",
        "- MAPE is calculated on positive actuals only.",
        "- Undefined percentage metrics are displayed as N/A.",
        "- Bias is prediction minus actual, in units.",
        "- Demand classes are determined using training data only.",
        "- Unseen training series are labelled cold_start.",
        "- Price-weighted metrics use realised evaluation prices",
        "  for retrospective business scoring, not prediction inputs.",
        "- Test metrics are frozen benchmarks, not tuning criteria.",
        "- Prophet individual-series comparisons require its",
        "  selected-series subset of the shared evaluation index.",
        "- Aggregate Prophet forecasts require separate evaluation.",
        "",
    ]

    for kind, heading in [
        ("overall", "Overall results"),
        ("demand_class", "Results by demand class"),
        ("Category", "Results by category"),
        ("Store_ID", "Results by store"),
    ]:

        sections.append(f"## {heading}")
        sections.append("")

        table = display.loc[
            display["segment_type"].eq(kind),
            display_columns,
        ].sort_values([
            "horizon",
            "split",
            "segment",
            "baseline",
        ])

        sections.append(markdown_table(table))
        sections.append("")

    report_path = REPORTS_DIR / "baseline_metrics.md"

    report_path.write_text(
        "\n".join(sections) + "\n",
        encoding="utf-8",
    )

    manifest = {
        "status": "baseline_generation_complete",
        "horizons": [7, 14, 30],
        "baseline_names": BASELINE_NAMES,
        "evaluation_index": "eval_index_all_models.parquet",
        "evaluation_target": "y_raw",
        "historical_target": "y_clean",
        "evaluation_rows_per_horizon": len(common),
        "split_counts": expected_counts,
        "metric_rows": len(metrics_frame),
        "overall_metric_rows": len(overall),
        "wmape_unit": "fraction",
        "mape_unit": "percentage",
        "bias_unit": "sales_units",
        "demand_classes_training_only": True,
        "test_used_for_tuning": False,
        "datasets": summaries,
        "seconds": round(
            time.perf_counter() - started, 2
        ),
    }

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\n=== OVERALL BASELINE RESULTS ===")

    summary = display.loc[
        display["segment_type"].eq("overall"),
        [
            "horizon",
            "split",
            "baseline",
            "n",
            "WMAPE_pct",
            "MAE",
            "RMSE",
            "Bias",
        ],
    ]

    print(summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    ))

    print("\n=== EVALUATION COVERAGE BY DEMAND CLASS ===")

    coverage = metrics_frame.loc[
        metrics_frame["segment_type"].eq("demand_class")
        & metrics_frame["horizon"].eq(7)
        & metrics_frame["baseline"].eq("seasonal_naive"),
        ["split", "segment", "n"],
    ]

    print(coverage.to_string(index=False))

    print("\n=== OUTPUT ARTIFACTS ===")

    for file in sorted(out_dir.iterdir()):
        print(file.name)

    print(report_path)

    print(f"Total metric rows: {len(metrics_frame):,}")
    print(f"Total seconds: {manifest['seconds']}")
    print("\nALL TASK 9.2 CHECKS PASSED")


if __name__ == "__main__":
    main()
