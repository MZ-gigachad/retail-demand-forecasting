
"""Export the current development feature registry."""

import argparse
from collections import Counter

import pandas as pd

from src.config import (
    CFG,
    MODELS_DIR,
    PROCESSED_DIR,
    ROOT,
)
from src.features.base import (
    FORBIDDEN_COLUMNS,
    check_no_forbidden,
)
from src.features.pipeline import FeaturePipeline
from src.features.registry import REGISTRY


def generate_catalog():

    clean = pd.read_parquet(
        PROCESSED_DIR / "clean_sales.parquet"
    )

    keys = ["Store_ID", "Product_ID"]

    selected = (
        clean[keys]
        .drop_duplicates()
        .sample(n=12, random_state=42)
    )

    sample = clean.merge(
        selected,
        on=keys,
        validate="many_to_one",
    )

    del clean

    pipeline = FeaturePipeline.load(
        MODELS_DIR / "pipeline_dev" / "h7"
    )

    assert pipeline.fit_end == pd.Timestamp(
        CFG["split"]["train_end"]
    )

    frame, columns = pipeline.transform(sample)

    assert len(columns) == 79
    assert len(set(columns)) == 79

    check_no_forbidden(columns)

    assert set(columns) == set(REGISTRY)

    counts = Counter(
        REGISTRY[name].availability
        for name in columns
    )

    lines = [
        "# Feature Catalog",
        "",
        "Generated from the current feature registry.",
        "",
        "## 1. Conventions",
        "",
        "- lag_k at horizon h uses y[t - k - (h - 1)].",
        "- Historical rolling statistics use a shift of h days.",
        "- Development horizons: 7, 14 and 30 days.",
        f"- Development fit cutoff: {pipeline.fit_end.date()}.",
        "- Direct-model serving buckets: 1-7, 8-14, 15-30.",
        "",
        "## 2. Availability classes",
        "",
        "| Class | Meaning | Features |",
        "|---|---|---:|",
        f"| K | Known in advance | {counts['K']} |",
        f"| H | Horizon-shifted history | {counts['H']} |",
        f"| P | Conditional planned inputs | {counts['P']} |",
        f"| S | Static attributes | {counts['S']} |",
        "",
        "Planned inputs are excluded from default deployable sets.",
        "",
        "## 3. Forbidden columns",
        "",
    ]

    for name in sorted(FORBIDDEN_COLUMNS):

        lines.append(f"- `{name}`")

    lines.extend([
        "",
        "## 4. Feature groups",
        "",
        "| Group | Count |",
        "|---|---:|",
    ])

    groups = Counter(
        REGISTRY[name].group
        for name in columns
    )

    for group, count in sorted(groups.items()):

        lines.append(f"| {group} | {count} |")

    lines.extend([
        "",
        "## 5. Registered features",
        "",
        "| Feature | Group | Class | Horizon-shifted | "
        "Warm-up days | Models | Description |",
        "|---|---|---|---|---:|---|---|",
    ])

    for name in columns:

        spec = REGISTRY[name]

        description = str(
            spec.description
        ).replace("|", "/").replace("\n", " ")

        models = ", ".join(spec.models)

        lines.append(
            f"| `{name}` | {spec.group} | "
            f"{spec.availability} | "
            f"{spec.horizon_shifted} | "
            f"{spec.warmup_days} | "
            f"{models} | {description} |"
        )

    lines.extend([
        "",
        "## 6. Default model feature sets",
        "",
    ])

    for name, features in pipeline.feature_sets_.items():

        check_no_forbidden(features)

        assert all(
            REGISTRY[f].availability != "P"
            for f in features
        )

        lines.extend([
            f"### {name}",
            "",
            f"Registered features: {len(features)}",
            "",
        ])

        for feature in features:

            lines.append(f"- `{feature}`")

        lines.append("")

    lines.extend([
        "## 7. Model-specific implementation notes",
        "",
        "- CatBoost uses horizon-specific tabular feature sets.",
        "- LSTM currently consumes six calendar covariates, "
        "one scaled historical target and four static codes.",
        "- The registry LSTM set is a candidate feature inventory, "
        "not the current LSTM tensor schema.",
        "- Prophet uses native holidays by default; "
        "external regressors require verified availability.",
        "- The registry Prophet set is a candidate inventory, "
        "not a claim that all regressors are used.",
        "- See docs/datasets.md for actual dataset layouts.",
        "",
        "## 8. Leakage controls",
        "",
        "- Fitted preprocessing uses training observations only.",
        "- Unknown categorical values use a reserved encoding.",
        "- Unverified future plans are excluded by default.",
        "- Historical features are horizon-shifted.",
        "- Sampled serving parity and perturbation checks passed.",
        "- See reports/leakage_report.md for scope and limitations.",
    ])

    return "\n".join(lines) + "\n"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--check",
        action="store_true",
    )

    args = parser.parse_args()

    content = generate_catalog()

    output = ROOT / "docs" / "feature_catalog.md"

    if args.check:

        assert output.read_text(
            encoding="utf-8"
        ) == content, "Feature catalog is stale"

        print("PASS: Feature catalog matches current registry")

    else:

        output.write_text(
            content,
            encoding="utf-8",
        )

        print("PASS: Feature catalog regenerated")

    print("Registered features: 79")


if __name__ == "__main__":
    main()
