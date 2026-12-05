"""Unified development pipeline command-line interface."""

import argparse
import subprocess
import sys
import time

from src.config import (
    EXTERNAL_DIR,
    INTERIM_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    ROOT,
)

STEPS = (
    "assemble",
    "clean",
    "features",
    "datasets",
    "baselines",
    "checks",
    "docs",
)


def require(*paths):

    missing = [
        str(path)
        for path in paths
        if not path.exists()
    ]

    if missing:

        raise FileNotFoundError(
            "Required inputs are missing:\n"
            + "\n".join(missing)
        )


def run_module(module, *args):

    command = [
        sys.executable,
        "-m",
        module,
        *args,
    ]

    print(
        "Executing:",
        " ".join(command),
        flush=True,
    )

    subprocess.run(
        command,
        cwd=ROOT,
        check=True,
    )


def assemble():
    raw = RAW_DIR / "m5_original"

    require(
        raw / "calendar.csv",
        raw / "sell_prices.csv",
        raw / "sales_train_evaluation.csv",
    )

    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    run_module("scripts.build_interim_data")

    require(
        INTERIM_DIR / "m5_subset_long.parquet",
    )

    run_module("src.data.assemble")

    require(
        RAW_DIR / "retail_demand_raw.parquet",
        INTERIM_DIR / "product_master.parquet",
        INTERIM_DIR / "store_master.parquet",
        EXTERNAL_DIR / "product_master.parquet",
        EXTERNAL_DIR / "store_master.parquet",
    )


def clean():

    require(
        RAW_DIR / "retail_demand_raw.parquet",
        EXTERNAL_DIR / "product_master.parquet",
        EXTERNAL_DIR / "store_master.parquet",
    )

    run_module("src.preprocessing.cleaning")

    require(
        PROCESSED_DIR / "clean_sales.parquet"
    )


def features():

    require(
        PROCESSED_DIR / "clean_sales.parquet",
        EXTERNAL_DIR / "product_master.parquet",
        EXTERNAL_DIR / "store_master.parquet",
    )

    run_module(
        "src.datasets.prepare_development",
        "--features-only",
    )


def datasets():

    require(
        PROCESSED_DIR / "clean_sales.parquet",
        EXTERNAL_DIR / "product_master.parquet",
        EXTERNAL_DIR / "store_master.parquet",
    )

    run_module(
        "src.datasets.prepare_development"
    )

    run_module("src.datasets.catboost_data")
    run_module("src.datasets.prophet_data")
    run_module("src.datasets.lstm_data")

    run_module(
        "src.datasets.prepare_development",
        "--finalize-only",
    )


def baselines():

    require(
        PROCESSED_DIR / "clean_sales.parquet",
        PROCESSED_DIR / "eval_index_all_models.parquet",
        PROCESSED_DIR
        / "prophet"
        / "training_series_classes.parquet",
    )

    run_module(
        "src.evaluation.run_baselines"
    )


def checks():

    require(
        PROCESSED_DIR / "eval_index_all_models.parquet",
        PROCESSED_DIR / "baselines",
        PROCESSED_DIR / "catboost",
        PROCESSED_DIR / "prophet",
        PROCESSED_DIR / "lstm",
        MODELS_DIR / "pipeline_dev",
    )

    run_module("scripts.check_leakage")


def docs():

    require(
        PROCESSED_DIR / "eval_index_all_models.parquet",
        ROOT / "reports" / "leakage_stage3.json",
    )

    run_module("scripts.export_feature_catalog")
    run_module("scripts.export_dataset_docs")


HANDLERS = {
    "assemble": assemble,
    "clean": clean,
    "features": features,
    "datasets": datasets,
    "baselines": baselines,
    "checks": checks,
    "docs": docs,
}


def parse_steps(value):

    requested = [
        item.strip()
        for item in value.split(",")
        if item.strip()
    ]

    if not requested:

        raise ValueError(
            "At least one pipeline step is required."
        )

    unknown = set(requested) - set(STEPS)

    if unknown:

        raise ValueError(
            "Unknown pipeline steps: "
            + ", ".join(sorted(unknown))
        )

    if len(requested) != len(set(requested)):

        raise ValueError(
            "Duplicate pipeline steps are not allowed."
        )

    return [
        step
        for step in STEPS
        if step in requested
    ]


def run(steps, dry_run=False):

    started = time.perf_counter()

    print("\n=== RETAIL FORECASTING PIPELINE ===")
    print("Fit mode: development")
    print("Steps:", ", ".join(steps))

    if dry_run:

        for index, step in enumerate(steps, 1):

            print(f"{index}. {step}")

        print("DRY RUN: No artifacts modified.")
        return

    for step in steps:

        step_start = time.perf_counter()

        print(
            f"\n=== START: {step.upper()} ===",
            flush=True,
        )

        HANDLERS[step]()

        elapsed = (
            time.perf_counter() - step_start
        )

        print(
            f"PASS: {step} completed "
            f"in {elapsed:.2f} seconds",
            flush=True,
        )

    print("\n=== PIPELINE COMPLETE ===")

    print(
        f"Total runtime: "
        f"{time.perf_counter() - started:.2f} seconds"
    )


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Retail demand forecasting "
            "development pipeline"
        )
    )

    parser.add_argument(
        "--steps",
        default=",".join(STEPS),
        help="Comma-separated pipeline steps.",
    )

    parser.add_argument(
        "--fit",
        choices=["dev", "trainval", "deploy"],
        default="dev",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show execution order without modifying files.",
    )

    args = parser.parse_args()

    if args.fit != "dev":

        parser.error(
            "Only development fitting is implemented. "
            "Train-validation and deployment refits "
            "require future implementation."
        )

    try:

        steps = parse_steps(args.steps)

        run(
            steps,
            dry_run=args.dry_run,
        )

    except (
        ValueError,
        FileNotFoundError,
        subprocess.CalledProcessError,
    ) as exc:

        parser.exit(
            1,
            f"\nPIPELINE FAILED: {exc}\n",
        )


if __name__ == "__main__":
    main()
