
"""Run all Day 7 leakage checks and consolidate results."""

import json
import subprocess
import sys

from src.config import REPORTS_DIR


def main():

    stages = [
        ("scripts.check_dataset_leakage", "leakage_stage1.json"),
        ("scripts.check_feature_leakage", "leakage_stage2.json"),
        ("scripts.check_provenance", "leakage_stage3.json"),
    ]

    results = []
    reports = []
    failed_processes = []

    for module, filename in stages:

        path = REPORTS_DIR / filename

        # Never accept a stale report from an earlier execution.
        path.unlink(missing_ok=True)

        print(f"\n=== RUNNING {module} ===", flush=True)

        process = subprocess.run([
            sys.executable, "-m", module
        ])

        if process.returncode != 0:

            failed_processes.append(module)

        if not path.exists():

            results.append({
                "check": module,
                "status": "FAIL",
                "detail": "No fresh report generated",
                "seconds": 0,
            })

            continue

        report = json.loads(
            path.read_text(encoding="utf-8")
        )

        reports.append(report)
        results.extend(report["checks"])

    failed = sum(
        row["status"] == "FAIL"
        for row in results
    )

    passed = len(results) - failed

    lines = [
        "# Day 7 Leakage and Consistency Report",
        "",
        f"- Passed checks: {passed}",
        f"- Failed checks: {failed}",
        f"- Failed stage processes: {len(failed_processes)}",
        "",
        "| Check | Status | Details | Seconds |",
        "|---|---|---|---:|",
    ]

    for row in results:

        detail = str(row["detail"]).replace(
            "|", "/"
        ).replace("\n", " ")

        lines.append(
            f"| {row['check']} | {row['status']} | "
            f"{detail} | {row['seconds']} |"
        )

    lines.extend([
        "",
        "## Issues found and fixed",
        "",
        "The initial random audit sample failed price-quartile "
        "validation. A deterministic price-diverse sample "
        "was substituted without weakening production validation.",
        "",
        "Unverified planned features are excluded from "
        "deployment parity. Training-only comparisons "
        "also verify all feature columns.",
        "",
        "## Scope and limitations",
        "",
        "- Perturbation and serving checks are sampled.",
        "- Scaler provenance is independently recomputed.",
        "- Climatology uses the existing fitter on training-only data.",
        "- Reproducibility covers sampled transformations and "
        "pipeline serialization, not two complete raw-data rebuilds.",
        "- Prophet aggregate forecasts require separate evaluation.",
        "- Test drift is informational and must not drive tuning.",
        "",
        "## Informational diagnostics",
        "",
    ])

    for report in reports:

        if "informational" in report:

            lines.extend([
                "```json",
                json.dumps(
                    report["informational"],
                    indent=2,
                ),
                "```",
            ])

    output = REPORTS_DIR / "leakage_report.md"

    output.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\n=== FINAL LEAKAGE AUDIT ===")
    print(f"Passed: {passed}/{len(results)}")
    print(f"Failed: {failed}")
    print(f"Failed stage processes: {len(failed_processes)}")
    print(f"Report: {output}")

    if failed or failed_processes:
        raise SystemExit(1)

    print("ALL LEAKAGE AUDIT STAGES PASSED")


if __name__ == "__main__":
    main()
