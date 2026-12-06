"""Experiment tracking and explicit test-access authorization."""

import csv
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np

from src.config import REPORTS_DIR, ROOT

EXPERIMENT_FIELDS = [
    "exp_id",
    "timestamp",
    "model",
    "variant",
    "params_json",
    "feature_set",
    "horizon_or_bucket",
    "split",
    "WMAPE",
    "MAE",
    "RMSE",
    "Bias",
    "n_rows",
    "train_seconds",
    "predict_seconds",
    "n_params",
    "seed",
    "git_commit",
    "config_hash",
    "notes",
]

ACCESS_FIELDS = [
    "timestamp",
    "split",
    "caller",
    "git_commit",
    "authorized",
    "reason",
]


def utc_timestamp():
    return datetime.now(timezone.utc).isoformat()


def git_commit():
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    return result.stdout.strip()


def config_hash(path=None):
    path = ROOT / "config.yaml" if path is None else Path(path)

    return hashlib.sha256(path.read_bytes()).hexdigest()


def append_csv(path, fields, row):
    """Append one record from the controlling process."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    exists = path.exists() and path.stat().st_size > 0

    if exists:
        with path.open(
            "r", newline="", encoding="utf-8"
        ) as handle:
            header = next(csv.reader(handle))

        if header != fields:
            raise ValueError(f"CSV schema mismatch: {path}")

    with path.open(
        "a", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            extrasaction="raise",
        )

        if not exists:
            writer.writeheader()

        writer.writerow(row)


def authorize_split(
    split,
    *,
    allow_test=False,
    caller="unspecified",
    audit_path=None,
):
    """Require explicit dual authorization for held-out test scoring."""
    if split == "val":
        return

    if split != "test":
        raise ValueError(f"Invalid evaluation split: {split}")

    enabled = (
        allow_test is True
        and os.environ.get("ALLOW_TEST_SCORING") == "1"
    )

    reason = (
        "Explicit authorization and environment flag present"
        if enabled
        else "Test scoring locked"
    )

    path = (
        REPORTS_DIR / "test_access_log.csv"
        if audit_path is None
        else Path(audit_path)
    )

    append_csv(path, ACCESS_FIELDS, {
        "timestamp": utc_timestamp(),
        "split": split,
        "caller": caller,
        "git_commit": git_commit(),
        "authorized": enabled,
        "reason": reason,
    })

    if not enabled:
        raise PermissionError(
            "Test scoring requires allow_test=True "
            "and ALLOW_TEST_SCORING=1"
        )


def log_experiment(
    *,
    model,
    variant,
    params,
    metrics,
    split="val",
    feature_set="default",
    horizon_or_bucket="all",
    train_seconds=0.0,
    predict_seconds=0.0,
    n_params=None,
    seed=42,
    notes="",
    path=None,
    allow_test=False,
    audit_path=None,
):
    """Persist metrics and reproducibility metadata."""
    authorize_split(
        split,
        allow_test=allow_test,
        caller="log_experiment",
        audit_path=audit_path,
    )

    for name in ("MAE", "RMSE", "Bias", "WMAPE", "n"):
        if name not in metrics:
            raise ValueError(f"Missing metric: {name}")

    if int(metrics["n"]) <= 0:
        raise ValueError("Experiment must contain scored rows")

    for name in ("MAE", "RMSE", "Bias"):
        if not np.isfinite(metrics[name]):
            raise ValueError(f"Non-finite metric: {name}")

    if metrics["MAE"] < 0 or metrics["RMSE"] < 0:
        raise ValueError("Negative error metric")

    wmape = float(metrics["WMAPE"])

    if not np.isnan(wmape) and (
        not np.isfinite(wmape) or wmape < 0
    ):
        raise ValueError("Invalid WMAPE")

    for value in (train_seconds, predict_seconds):
        if not np.isfinite(value) or value < 0:
            raise ValueError("Invalid experiment runtime")

    dirty = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    if dirty:
        notes = (
            notes + "; working_tree_dirty=true"
        ).strip("; ")

    exp_id = uuid4().hex

    row = {
        "exp_id": exp_id,
        "timestamp": utc_timestamp(),
        "model": model,
        "variant": variant,
        "params_json": json.dumps(
            params,
            sort_keys=True,
            allow_nan=False,
        ),
        "feature_set": feature_set,
        "horizon_or_bucket": horizon_or_bucket,
        "split": split,
        "WMAPE": "" if np.isnan(wmape) else wmape,
        "MAE": float(metrics["MAE"]),
        "RMSE": float(metrics["RMSE"]),
        "Bias": float(metrics["Bias"]),
        "n_rows": int(metrics["n"]),
        "train_seconds": float(train_seconds),
        "predict_seconds": float(predict_seconds),
        "n_params": "" if n_params is None else int(n_params),
        "seed": int(seed),
        "git_commit": git_commit(),
        "config_hash": config_hash(),
        "notes": notes,
    }

    output = (
        REPORTS_DIR / "experiments.csv"
        if path is None
        else Path(path)
    )

    append_csv(output, EXPERIMENT_FIELDS, row)

    return exp_id
