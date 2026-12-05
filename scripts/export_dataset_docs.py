
"""Generate the model-ready dataset data card and manifest."""

import hashlib
import json
import subprocess
from datetime import datetime, timezone

import pandas as pd
import pyarrow.parquet as pq

from src.config import (
    CFG,
    MODELS_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    ROOT,
)
from src.features.pipeline import FeaturePipeline

SERIES = ["Store_ID", "Product_ID"]


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def describe_file(path):

    result = {
        "path": path.relative_to(ROOT).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }

    if path.suffix == ".parquet":

        parquet = pq.ParquetFile(path)

        result["rows"] = parquet.metadata.num_rows

        result["columns"] = [
            {
                "name": field.name,
                "type": str(field.type),
            }
            for field in parquet.schema_arrow
        ]

    return result


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def main():

    print("=== GENERATING DATASET MANIFEST ===")

    config_path = ROOT / "config.yaml"

    clean_path = (
        PROCESSED_DIR / "clean_sales.parquet"
    )

    clean = pd.read_parquet(
        clean_path,
        columns=[
            "Date",
            "Store_ID",
            "Product_ID",
            "Holiday",
            "Holiday_Name",
        ],
    )

    split = CFG["split"]

    train_end = pd.Timestamp(split["train_end"])

    ranges = {
        "train": (
            clean["Date"].min(),
            train_end,
        ),
        "val": (
            pd.Timestamp(split["val_start"]),
            pd.Timestamp(split["val_end"]),
        ),
        "test": (
            pd.Timestamp(split["test_start"]),
            pd.Timestamp(split["test_end"]),
        ),
        "excluded": (
            pd.Timestamp(split["test_end"])
            + pd.Timedelta(days=1),
            clean["Date"].max(),
        ),
    }

    split_stats = {}

    for name, (start, end) in ranges.items():

        frame = clean.loc[
            clean["Date"].between(start, end)
        ]

        holidays = frame.loc[
            frame["Holiday"].eq(1),
            ["Date", "Holiday_Name"],
        ].drop_duplicates()

        split_stats[name] = {
            "start": start.date().isoformat(),
            "end": end.date().isoformat(),
            "days": (end - start).days + 1,
            "rows": len(frame),
            "series": len(
                frame[SERIES].drop_duplicates()
            ),
            "holiday_dates": int(
                holidays["Date"].nunique()
            ),
            "holiday_names": sorted(
                holidays["Holiday_Name"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            ),
        }

    assert sum(
        item["rows"]
        for item in split_stats.values()
    ) == len(clean)

    manifest = {
        "created": datetime.now(
            timezone.utc
        ).isoformat(),

        "status": "development_datasets",

        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
        ).strip(),

        "git_worktree_dirty": bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=ROOT,
                text=True,
            ).strip()
        ),

        "config_hash": sha256(config_path),

        "data": {
            "clean_sales_sha256": sha256(clean_path),
            "rows": len(clean),
            "series": len(
                clean[SERIES].drop_duplicates()
            ),
            "date_min": clean["Date"].min().date().isoformat(),
            "date_max": clean["Date"].max().date().isoformat(),
        },

        "split": split,

        "split_statistics": split_stats,

        "horizons": [7, 14, 30],

        "datasets": {},

        "artefacts": {
            "pipeline_dev": {}
        },

        "evaluation": {},
    }

    del clean

    for name in [
        "catboost",
        "prophet",
        "lstm",
        "baselines",
    ]:

        folder = PROCESSED_DIR / name

        assert folder.exists(), folder

        print(f"Hashing {name} artifacts...")

        files = []

        for file in sorted(folder.rglob("*")):

            if file.is_file():

                files.append(
                    describe_file(file)
                )

        manifest["datasets"][name] = {
            "file_count": len(files),
            "total_bytes": sum(
                item["bytes"] for item in files
            ),
            "files": files,
        }

        metadata = folder / "manifest.json"

        if metadata.exists():

            manifest["datasets"][name]["metadata"] = (
                read_json(metadata)
            )

    for h in [7, 14, 30]:

        folder = (
            MODELS_DIR
            / "pipeline_dev"
            / f"h{h}"
        )

        fitted = FeaturePipeline.load(folder)

        assert fitted.fit_end == train_end

        manifest["artefacts"]["pipeline_dev"][f"h{h}"] = {
            "fit_end": fitted.fit_end.date().isoformat(),
            "fit_rows": fitted.fit_rows_,
            "feature_count": len(fitted.feature_cols_),
            "feature_sets": fitted.feature_sets_,
            "categorical_features": list(
                fitted.cat_levels_
            ),
            "series_with_fallback_scaler": int(
                fitted.scalers_["fallback_used"].sum()
            ),
            "files": [
                describe_file(file)
                for file in sorted(folder.iterdir())
                if file.is_file()
            ],
        }

    for name, file in [
        (
            "initial",
            PROCESSED_DIR / "eval_index.parquet",
        ),
        (
            "shared_all_models",
            PROCESSED_DIR / "eval_index_all_models.parquet",
        ),
        (
            "prophet_selected",
            PROCESSED_DIR
            / "prophet"
            / "eval_index_selected.parquet",
        ),
    ]:

        frame = pd.read_parquet(file)

        manifest["evaluation"][name] = {
            **describe_file(file),
            "split_counts": frame[
                "split"
            ].value_counts().to_dict(),
        }

    manifest["eval_index"] = (
        manifest["evaluation"]["shared_all_models"]
    )

    audit_reports = [
        read_json(
            REPORTS_DIR / f"leakage_stage{i}.json"
        )
        for i in [1, 2, 3]
    ]

    assert all(
        report["failed"] == 0
        for report in audit_reports
    )

    manifest["leakage_audit"] = {
        "passed": sum(
            report["passed"]
            for report in audit_reports
        ),
        "failed": 0,
        "report": "reports/leakage_report.md",
        "scope": "sampled and full-data checks",
    }

    manifest_path = MODELS_DIR / "manifest.json"

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    print("PASS: Machine-readable manifest created")

    lines = [
        "# Model-Ready Datasets",
        "",
        "## Overview",
        "",
        "Retail Demand Forecasting and Inventory Optimization Platform.",
        "",
        "The datasets originate from the M5 Forecasting Accuracy "
        "benchmark with documented retail adaptations. "
        "Observed sales are used as a proxy for demand.",
        "",
        "The current release contains development preprocessing "
        "artifacts and model-ready datasets, not trained forecasting models.",
        "",
        f"- Clean observations: {manifest['data']['rows']:,}",
        f"- Store-product series: {manifest['data']['series']:,}",
        f"- First date: {manifest['data']['date_min']}",
        f"- Last date: {manifest['data']['date_max']}",
        "",
        "## Chronological split",
        "",
        "| Split | Start | End | Days | Rows | Series | Holiday dates |",
        "|---|---|---|---:|---:|---:|---:|",
    ]

    for name, item in split_stats.items():

        lines.append(
            f"| {name} | {item['start']} | {item['end']} | "
            f"{item['days']} | {item['rows']:,} | "
            f"{item['series']:,} | {item['holiday_dates']} |"
        )

    lines.extend([
        "",
        "The chronological split prevents random mixing of past "
        "and future observations. The final seven days are excluded "
        "under the configured lookahead policy.",
        "",
        "### Holidays represented in each split",
        "",
    ])

    for name, item in split_stats.items():

        names = ", ".join(item["holiday_names"])

        lines.append(
            f"- **{name}:** {names or 'None'}"
        )

    lines.extend([
        "",
        "## Evaluation protocol",
        "",
        "- Training target: cleaned Units_Sold.",
        "- Evaluation target: valid Units_Sold_Raw.",
        "- Minimum evaluation history: 90 days.",
        "- Repaired and invalid evaluation targets are excluded.",
        "- Direct horizons: 7, 14 and 30 days.",
        "- Serving buckets: days 1-7, 8-14 and 15-30.",
        "- Forecast information is restricted by the model horizon.",
        "- Test observations are not used for model selection.",
        "- Three expanding-window development CV folds are configured.",
        "",
        "| Evaluation scope | Total | Validation | Test |",
        "|---|---:|---:|---:|",
    ])

    for name, item in manifest["evaluation"].items():

        counts = item["split_counts"]

        lines.append(
            f"| {name} | {item['rows']:,} | "
            f"{counts.get('val', 0):,} | "
            f"{counts.get('test', 0):,} |"
        )

    lines.extend([
        "",
        "The original evaluation index is retained for provenance. "
        "Final cross-model scoring must use the shared all-model "
        "index. Prophet individual-series comparisons use the "
        "selected-series intersection.",
        "",
        "Existing CatBoost and Prophet in_eval flags refer to "
        "the initial evaluation policy and must not replace "
        "the finalized scoring indices.",
        "",
        "## CatBoost datasets",
        "",
        "Separate training, validation, test and expanded validation "
        "datasets are stored for each direct horizon.",
        "",
        "The feature lists distinguish full, lean and optional "
        "trend variants. Unverified planned features are excluded "
        "from the default deployable feature sets.",
        "",
        "Training rows are filtered using horizon-specific "
        "historical warm-up requirements.",
        "",
        "## Prophet datasets",
        "",
        "Aggregate levels include total, category, store and "
        "store-category series.",
        "",
        "Forty individual series are selected using training-only "
        "demand classification and ABC stratification.",
        "",
        "Native holiday regressors are available. Realized future "
        "prices and promotions are not assumed to be known at "
        "forecast time.",
        "",
        "Aggregate forecasts require separate evaluation.",
        "",
        "## LSTM datasets",
        "",
        "- Historical input length: 56 days.",
        "- Forecast output length: 30 days.",
        "- Historical input channels: 7.",
        "- Future calendar covariates: 6.",
        "- Static categorical codes: 4.",
        "- Training sample stride: 7 days.",
        "- Evaluation sample stride: 1 day.",
        "- Default batch size: 64.",
        "- Target scaling: per-series log1p standardization.",
        "- Category/global fallback handles weak or unseen series.",
        "- Entire target windows must remain inside their split.",
        "- Memory-mapped arrays avoid loading every window into RAM.",
        "",
        "Example loading code:",
        "",
        "```python",
        "from src.config import PROCESSED_DIR",
        "from src.datasets.lstm_generator import LSTMBatchGenerator",
        "",
        "generator = LSTMBatchGenerator(",
        "    PROCESSED_DIR / 'lstm',",
        "    split='train',",
        "    batch_size=64,",
        "    shuffle=True,",
        ")",
        "inputs, targets = generator[0]",
        "```",
        "",
        "## Dataset inventory",
        "",
        "| Dataset | Files | Total size (MiB) |",
        "|---|---:|---:|",
    ])

    for name, item in manifest["datasets"].items():

        lines.append(
            f"| {name} | {item['file_count']} | "
            f"{item['total_bytes'] / 1048576:.2f} |"
        )

    for name, item in manifest["datasets"].items():

        lines.extend([
            "",
            f"### {name} files",
            "",
            "| File | Rows | Size (MiB) |",
            "|---|---:|---:|",
        ])

        for file in item["files"]:

            rows = (
                f"{file['rows']:,}"
                if "rows" in file else "-"
            )

            lines.append(
                f"| `{file['path']}` | {rows} | "
                f"{file['bytes'] / 1048576:.3f} |"
            )

    lines.extend([
        "",
        "## Fitted preprocessing artifacts",
        "",
        "| Horizon | Fit cutoff | Fit rows | Features | Fallback scalers |",
        "|---|---|---:|---:|---:|",
    ])

    for name, item in (
        manifest["artefacts"]["pipeline_dev"].items()
    ):

        lines.append(
            f"| {name} | {item['fit_end']} | "
            f"{item['fit_rows']:,} | "
            f"{item['feature_count']} | "
            f"{item['series_with_fallback_scaler']} |"
        )

    lines.extend([
        "",
        "Development preprocessing is fitted on training rows only. "
        "Train-validation and deployment refits are future lifecycle "
        "stages and are not represented as completed artifacts.",
        "",
        "## Leakage controls",
        "",
        f"- Passed audit checks: {manifest['leakage_audit']['passed']}.",
        "- Failed audit checks: 0.",
        "- Full-data and sampled verification are distinguished.",
        "- See [leakage report](../reports/leakage_report.md).",
        "- See [baseline metrics](../reports/baseline_metrics.md).",
        "",
        "## Known limitations",
        "",
        "- Inventory is simulated rather than observed warehouse stock.",
        "- Festival uplift and retail adaptations are semi-synthetic.",
        "- Promotions and prices include derived fields.",
        "- Recorded sales do not necessarily equal unconstrained demand.",
        "- Direct models use horizon-restricted historical information.",
        "- Unverified future plans are excluded from default features.",
        "- Cold-start series use fallback scaling.",
        "- Full raw-data rebuild reproducibility is not yet verified.",
        "- PostgreSQL, application APIs and dashboard are not part "
        "of the current dataset release.",
        "",
        "## Machine-readable provenance",
        "",
        "The generated models/manifest.json records artifact hashes, "
        "schemas, counts, configuration and source Git revision.",
        "",
        "A dirty-worktree flag indicates when generation occurred "
        "before the corresponding changes were committed.",
    ])

    output = ROOT / "docs" / "datasets.md"

    output.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("PASS: Dataset documentation created")

    print("\n=== MANIFEST SUMMARY ===")

    print("Clean rows:", manifest["data"]["rows"])
    print("Series:", manifest["data"]["series"])

    print(
        "Shared evaluation rows:",
        manifest["eval_index"]["rows"],
    )

    print(
        "Prophet evaluation rows:",
        manifest["evaluation"]["prophet_selected"]["rows"],
    )

    print(
        "Leakage checks:",
        manifest["leakage_audit"]["passed"],
    )

    print(
        "Hashed dataset files:",
        sum(
            item["file_count"]
            for item in manifest["datasets"].values()
        ),
    )

    print("Manifest:", manifest_path)
    print("Documentation:", output)

    print("\nTASK 11.1 COMPLETE")


if __name__ == "__main__":
    main()
