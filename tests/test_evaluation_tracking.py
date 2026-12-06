import csv

import pandas as pd
import pytest

from src.evaluation.backtest import load_truth, score
from src.evaluation.tracking import (
    ACCESS_FIELDS,
    EXPERIMENT_FIELDS,
    authorize_split,
    log_experiment,
)


@pytest.mark.parametrize(
    "allow_test,flag,expected",
    [
        (False, None, False),
        (True, None, False),
        (False, "1", False),
        (True, "0", False),
        (True, "1", True),
    ],
)
def test_dual_authorization(
    tmp_path, monkeypatch, allow_test, flag, expected
):
    if flag is None:
        monkeypatch.delenv(
            "ALLOW_TEST_SCORING", raising=False
        )
    else:
        monkeypatch.setenv("ALLOW_TEST_SCORING", flag)

    path = tmp_path / "access.csv"

    kwargs = {
        "allow_test": allow_test,
        "caller": "synthetic_test",
        "audit_path": path,
    }

    if expected:
        authorize_split("test", **kwargs)
    else:
        with pytest.raises(PermissionError):
            authorize_split("test", **kwargs)

    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 1
    assert rows[0]["authorized"] == str(expected)
    assert rows[0]["caller"] == "synthetic_test"
    assert len(rows[0]["git_commit"]) == 40


def test_validation_does_not_require_test_log(tmp_path):
    path = tmp_path / "access.csv"

    authorize_split("val", audit_path=path)

    assert not path.exists()


def test_guard_blocks_before_parquet_read(
    tmp_path, monkeypatch
):
    monkeypatch.delenv(
        "ALLOW_TEST_SCORING", raising=False
    )

    def forbidden_read(*args, **kwargs):
        pytest.fail("Unauthorized parquet read")

    monkeypatch.setattr(
        pd, "read_parquet", forbidden_read
    )

    with pytest.raises(PermissionError):
        load_truth(
            "test",
            root=tmp_path,
            audit_path=tmp_path / "access.csv",
        )


def test_authorized_synthetic_test_score(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("ALLOW_TEST_SCORING", "1")

    frame = pd.DataFrame({
        "split": ["test", "test"],
        "y_raw": [2.0, 3.0],
        "pred": [2.0, 3.0],
    })

    result = score(
        frame,
        allow_test=True,
        audit_path=tmp_path / "access.csv",
    )

    assert result["MAE"] == 0
    assert result["WMAPE"] == 0


def test_experiment_append(tmp_path):
    path = tmp_path / "experiments.csv"

    kwargs = {
        "model": "synthetic",
        "variant": "fixture",
        "params": {"seed": 42},
        "metrics": {
            "WMAPE": 0.2,
            "MAE": 1.0,
            "RMSE": 1.5,
            "Bias": 0.1,
            "n": 30,
        },
        "path": path,
    }

    first = log_experiment(**kwargs)
    second = log_experiment(**kwargs)

    assert first != second

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == EXPERIMENT_FIELDS
        rows = list(reader)

    assert len(rows) == 2
    assert rows[0]["WMAPE"] == "0.2"
    assert rows[0]["n_rows"] == "30"
    assert len(rows[0]["config_hash"]) == 64
    assert len(rows[0]["git_commit"]) == 40


def test_experiment_test_split_locked(
    tmp_path, monkeypatch
):
    monkeypatch.delenv(
        "ALLOW_TEST_SCORING", raising=False
    )

    path = tmp_path / "experiments.csv"

    with pytest.raises(PermissionError):
        log_experiment(
            model="synthetic",
            variant="fixture",
            params={},
            metrics={},
            split="test",
            path=path,
            audit_path=tmp_path / "access.csv",
        )

    assert not path.exists()


def test_access_log_schema(tmp_path):
    path = tmp_path / "access.csv"

    with pytest.raises(PermissionError):
        authorize_split(
            "test",
            allow_test=False,
            audit_path=path,
        )

    with path.open(newline="", encoding="utf-8") as handle:
        assert next(csv.reader(handle)) == ACCESS_FIELDS
