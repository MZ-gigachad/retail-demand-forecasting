"""Tests for pipeline orchestration without benchmark data."""

import pytest

from src.pipeline import (
    HANDLERS,
    STEPS,
    parse_steps,
    require,
    run,
)


def test_default_steps():

    assert parse_steps(
        ",".join(STEPS)
    ) == list(STEPS)


def test_dependency_order():

    assert parse_steps(
        "checks,datasets,baselines"
    ) == [
        "datasets",
        "baselines",
        "checks",
    ]


@pytest.mark.parametrize(
    "value",
    ["", "unknown", "clean,clean"],
)
def test_invalid_steps(value):

    with pytest.raises(ValueError):

        parse_steps(value)


def test_missing_inputs(tmp_path):

    with pytest.raises(FileNotFoundError):

        require(
            tmp_path / "missing.parquet"
        )


def test_dry_run_does_not_execute(monkeypatch):

    def unexpected():

        pytest.fail(
            "Dry run executed a pipeline step"
        )

    for step in STEPS:

        monkeypatch.setitem(
            HANDLERS,
            step,
            unexpected,
        )

    run(
        list(STEPS),
        dry_run=True,
    )


def test_step_execution_order(monkeypatch):

    calls = []

    for step in STEPS:

        monkeypatch.setitem(
            HANDLERS,
            step,
            lambda name=step: calls.append(name),
        )

    selected = parse_steps(
        "baselines,datasets"
    )

    run(selected)

    assert calls == [
        "datasets",
        "baselines",
    ]


def test_stop_after_failure(monkeypatch):

    calls = []

    def failure():

        raise ValueError("Expected failure")

    monkeypatch.setitem(
        HANDLERS,
        "clean",
        failure,
    )

    monkeypatch.setitem(
        HANDLERS,
        "datasets",
        lambda: calls.append("datasets"),
    )

    with pytest.raises(ValueError):

        run(["clean", "datasets"])

    assert not calls
