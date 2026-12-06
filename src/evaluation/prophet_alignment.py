"""Exact population alignment for aggregate Prophet evaluation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CFG, PROCESSED_DIR, REPORTS_DIR
from src.datasets.prophet_cohort import LEVEL_SPECS
from src.evaluation.backtest import (
    KEY,
    SERIES,
    add_lead_time,
    normalize_keys,
    split_blocks,
)
from src.evaluation.baselines import BASELINE_NAMES
from src.evaluation.metrics import report


def aggregate_population(frame, value_columns):
    """Aggregate a known store-product population."""
    output = []

    for level, (groups, prefix) in LEVEL_SPECS.items():
        aggregations = {
            col: (col, "sum")
            for col in value_columns
        }

        aggregations["n_series"] = (
            "Product_ID", "size"
        )

        result = frame.groupby(
            ["Date"] + groups,
            observed=True,
        ).agg(**aggregations).reset_index()

        result["level"] = level

        if groups:
            result["unique_id"] = (
                prefix
                + result[groups].astype(str).agg(
                    "|".join, axis=1
                )
            )
        else:
            result["unique_id"] = "total"

        output.append(
            result[
                ["Date", "unique_id", "level", "n_series"]
                + value_columns
            ]
        )

    return pd.concat(output, ignore_index=True)


def align_population(cohort_truth, index):
    """Identify aggregate dates with complete cohort coverage."""
    cohort_truth = normalize_keys(cohort_truth)
    index = normalize_keys(index)

    if not index["split"].eq("val").all():
        raise PermissionError("Validation alignment only")

    matched = cohort_truth.merge(
        index[KEY],
        on=KEY,
        how="inner",
        validate="one_to_one",
    )

    values = ["y_raw", "y_clean"]

    full = aggregate_population(
        cohort_truth, values
    )

    covered = aggregate_population(
        matched, values
    )

    keys = ["Date", "unique_id", "level"]

    alignment = full.merge(
        covered,
        on=keys,
        how="left",
        validate="one_to_one",
        suffixes=("_full", "_matched"),
    )

    for col in (
        "n_series_matched",
        "y_raw_matched",
        "y_clean_matched",
    ):
        alignment[col] = alignment[col].fillna(0)

    alignment["missing_series"] = (
        alignment["n_series_full"]
        - alignment["n_series_matched"]
    )

    alignment["complete"] = (
        alignment["missing_series"].eq(0)
    )

    alignment["missing_units"] = (
        alignment["y_raw_full"]
        - alignment["y_raw_matched"]
    )

    if alignment["missing_series"].lt(0).any():
        raise ValueError("Invalid population coverage")

    if alignment["missing_units"].lt(0).any():
        raise ValueError("Invalid target coverage")

    alignment = add_lead_time(
        alignment, split_blocks("val")
    )

    return alignment, matched


def summarize_alignment(alignment, protocol):
    records = []

    for level, frame in alignment.groupby("level"):
        full_units = float(frame["y_raw_full"].sum())
        missing_units = float(frame["missing_units"].sum())

        records.append({
            "protocol": protocol,
            "level": level,
            "group_dates": len(frame),
            "complete_group_dates": int(
                frame["complete"].sum()
            ),
            "incomplete_group_dates": int(
                (~frame["complete"]).sum()
            ),
            "complete_share": float(
                frame["complete"].mean()
            ),
            "full_units": full_units,
            "missing_units": missing_units,
            "basis_gap_pct": (
                100 * missing_units / full_units
                if full_units > 0 else np.nan
            ),
        })

    return pd.DataFrame(records)


def main():
    root = Path(PROCESSED_DIR)
    output = root / "prophet"
    reports = Path(REPORTS_DIR)

    split = CFG["split"]

    start = pd.Timestamp(split["val_start"])
    end = pd.Timestamp(split["val_end"])

    cohort = pd.read_parquet(
        output / "cohort_series.parquet"
    )

    truth = pd.read_parquet(
        root / "clean_sales.parquet",
        columns=KEY + [
            "Category",
            "Units_Sold",
            "Units_Sold_Raw",
        ],
        filters=[
            ("Date", ">=", start),
            ("Date", "<=", end),
        ],
    ).rename(columns={
        "Units_Sold": "y_clean",
        "Units_Sold_Raw": "y_raw",
    })

    truth = normalize_keys(truth)

    cohort_truth = truth.merge(
        cohort[SERIES],
        on=SERIES,
        how="inner",
        validate="many_to_one",
    )

    assert len(cohort_truth) == 128160

    levels = pd.read_parquet(
        output / "levels_cohort.parquet",
        filters=[("split", "==", "val")],
    ).rename(columns={"ds": "Date"})

    full = aggregate_population(
        cohort_truth, ["y_raw", "y_clean"]
    )

    check = full.merge(
        levels,
        on=["Date", "unique_id", "level"],
        validate="one_to_one",
        suffixes=("_expected", "_saved"),
    )

    assert len(check) == len(full) == len(levels)

    assert check["y_raw_expected"].eq(
        check["y_raw_saved"]
    ).all()

    assert check["y_clean"].eq(check["y"]).all()

    assert check["n_series"].eq(
        check["n_active"]
    ).all()

    print("[PASS] Cohort truth matches saved aggregate targets")

    indices = {
        "rolling": pd.read_parquet(
            root / "eval_index_rolling_val_candidate.parquet"
        ),
        "legacy": pd.read_parquet(
            root / "eval_index_all_models.parquet",
            filters=[("split", "==", "val")],
        ),
    }

    summaries = []
    baseline_records = []

    for protocol, index in indices.items():
        print(f"\n===== {protocol.upper()} ALIGNMENT =====")

        alignment, matched = align_population(
            cohort_truth, index
        )

        summary = summarize_alignment(
            alignment, protocol
        )

        summaries.append(summary)

        print(f"Cohort rows matched: {len(matched):,}")

        print(
            summary[
                [
                    "level",
                    "group_dates",
                    "complete_group_dates",
                    "basis_gap_pct",
                ]
            ].to_string(index=False)
        )

        exact = alignment.loc[
            alignment["complete"]
        ].copy()

        keys = ["Date", "unique_id", "level"]

        exact_index = exact[
            keys + [
                "origin",
                "block",
                "lead_time",
                "bucket",
                "h_model",
                "n_series_full",
            ]
        ].rename(columns={
            "n_series_full": "n_series"
        })

        exact_index["split"] = "val"

        assert not exact_index.duplicated(keys).any()

        alignment.to_parquet(
            output / f"alignment_{protocol}_val.parquet",
            index=False,
            compression="zstd",
        )

        exact_index.to_parquet(
            output / f"eval_index_aggregate_{protocol}_val.parquet",
            index=False,
            compression="zstd",
        )

        matched[KEY].assign(
            split="val"
        ).to_parquet(
            output / f"eval_index_cohort_{protocol}_val.parquet",
            index=False,
            compression="zstd",
        )

        for name in BASELINE_NAMES:
            suffix = (
                "val" if protocol == "rolling"
                else "legacy_val"
            )

            forecasts = pd.read_parquet(
                root / "forecasts/baselines"
                / f"{name}_{suffix}.parquet"
            )

            forecasts = normalize_keys(forecasts)

            assert forecasts["split"].eq("val").all()

            predictions = matched.merge(
                forecasts[KEY + ["pred"]],
                on=KEY,
                how="left",
                validate="one_to_one",
            )

            assert predictions["pred"].notna().all()

            aggregated = aggregate_population(
                predictions,
                ["pred", "y_raw", "y_clean"],
            )

            scored = exact_index.merge(
                aggregated,
                on=keys,
                how="left",
                validate="one_to_one",
                suffixes=("_expected", "_actual"),
            )

            assert scored["n_series_expected"].eq(
                scored["n_series_actual"]
            ).all()

            assert scored["pred"].notna().all()

            scored = scored.rename(columns={
                "n_series_expected": "n_series"
            }).drop(columns="n_series_actual")

            scored["model"] = name
            scored["variant"] = protocol

            scored.to_parquet(
                output / f"{name}_aggregate_{protocol}_val.parquet",
                index=False,
                compression="zstd",
            )

            for level, group in scored.groupby("level"):
                metrics = report(
                    group, y="y_raw", p="pred"
                )

                baseline_records.append({
                    "protocol": protocol,
                    "model": name,
                    "level": level,
                    **metrics,
                })

        print(
            f"[PASS] Exact aggregate group-dates: "
            f"{len(exact_index):,}"
        )

    summary = pd.concat(
        summaries, ignore_index=True
    )

    benchmarks = pd.DataFrame(baseline_records)

    summary.to_csv(
        reports / "prophet_basis_gap.csv",
        index=False,
    )

    benchmarks.to_csv(
        reports / "prophet_aggregate_baselines.csv",
        index=False,
    )

    print("\n===== AGGREGATE BASELINE RANKING =====")

    display = benchmarks.copy()

    display["WMAPE_pct"] = display["WMAPE"] * 100

    print(
        display.sort_values(
            ["protocol", "level", "WMAPE"]
        )[
            [
                "protocol",
                "level",
                "model",
                "WMAPE_pct",
                "MAE",
                "n",
            ]
        ].to_string(index=False)
    )

    lines = [
        "# Prophet Aggregate Population Alignment",
        "",
        "Validation-only evaluation.",
        "",
        "## Population rules",
        "",
        "- Fixed cohort: 1,068 mature store-product series.",
        "- Full-cohort forecasts require full-cohort actuals.",
        "- Cross-model aggregate comparisons use complete group-dates only.",
        "- Missing series are not treated as zero-demand series.",
        "- Rolling and legacy protocols are reported separately.",
        "- CatBoost coverage remains unverified.",
        "- No held-out test targets loaded.",
        "",
        "## Basis-gap results",
        "",
        "| Protocol | Level | Group-dates | Complete | Basis gap (%) |",
        "|---|---|---:|---:|---:|",
    ]

    for row in summary.itertuples(index=False):
        lines.append(
            f"| {row.protocol} | {row.level} | "
            f"{row.group_dates} | "
            f"{row.complete_group_dates} | "
            f"{row.basis_gap_pct:.6f} |"
        )

    lines.extend([
        "",
        "## Exact-population baseline benchmarks",
        "",
        "| Protocol | Level | Model | WMAPE (%) | Rows |",
        "|---|---|---|---:|---:|",
    ])

    for row in benchmarks.itertuples(index=False):
        lines.append(
            f"| {row.protocol} | {row.level} | "
            f"{row.model} | {row.WMAPE * 100:.4f} | "
            f"{row.n} |"
        )

    (reports / "prophet_basis_gap.md").write_text(
        "\n".join(lines).rstrip() + "\n",
        encoding="utf-8",
    )

    manifest_path = output / "cohort_manifest.json"

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    manifest.update({
        "aggregate_alignment_prepared": True,
        "comparison_basis_finalized": False,
        "exact_group_dates_required": True,
        "catboost_coverage_verified": False,
        "alignment_protocols": ["rolling", "legacy"],
        "test_targets_loaded": False,
    })

    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n[PASS] Basis-gap reports generated")
    print("[PASS] Exact aggregate indices generated")
    print("[PASS] Matched aggregate baselines generated")
    print("[PASS] No test targets loaded")

    print("\nALL TASK 2.3 DATA CHECKS PASSED")


if __name__ == "__main__":
    main()
