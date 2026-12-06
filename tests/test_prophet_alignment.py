import pandas as pd
import pytest

from src.evaluation.backtest import KEY
from src.evaluation.prophet_alignment import (
    aggregate_population,
    align_population,
    summarize_alignment,
)


@pytest.fixture
def population():
    truth = pd.DataFrame({
        "Date": [pd.Timestamp("2015-05-22")] * 3,
        "Store_ID": ["S1", "S1", "S2"],
        "Product_ID": ["P1", "P2", "P1"],
        "Category": ["Food", "Home", "Food"],
        "y_raw": [2, 3, 5],
        "y_clean": [2, 3, 5],
    })

    index = truth[KEY].copy()
    index["split"] = "val"

    return truth, index


def test_full_population_alignment(population):
    truth, index = population

    result, matched = align_population(
        truth, index
    )

    assert len(matched) == 3
    assert result["complete"].all()
    assert result["missing_units"].eq(0).all()


def test_missing_series_detected(population):
    truth, index = population

    result, matched = align_population(
        truth, index.iloc[1:]
    )

    total = result.loc[
        result["level"].eq("total")
    ].iloc[0]

    assert len(matched) == 2
    assert not total["complete"]
    assert total["missing_series"] == 1
    assert total["missing_units"] == 2


def test_zero_sales_missing_series_detected(population):
    truth, index = population

    truth.loc[0, ["y_raw", "y_clean"]] = 0

    result, _ = align_population(
        truth, index.iloc[1:]
    )

    total = result.loc[
        result["level"].eq("total")
    ].iloc[0]

    assert total["missing_units"] == 0
    assert not total["complete"]


def test_basis_gap_calculation(population):
    truth, index = population

    result, _ = align_population(
        truth, index.iloc[1:]
    )

    summary = summarize_alignment(
        result, "rolling"
    )

    total = summary.loc[
        summary["level"].eq("total")
    ].iloc[0]

    assert total["basis_gap_pct"] == pytest.approx(20)


def test_hierarchy_totals(population):
    truth, _ = population

    result = aggregate_population(
        truth, ["y_raw", "y_clean"]
    )

    assert result.groupby(
        "level"
    )["y_raw"].sum().eq(10).all()


def test_test_split_rejected(population):
    truth, index = population

    index["split"] = "test"

    with pytest.raises(PermissionError):
        align_population(truth, index)


def test_duplicate_keys_rejected(population):
    truth, index = population

    duplicate = pd.concat(
        [index, index.iloc[:1]],
        ignore_index=True,
    )

    with pytest.raises(ValueError):
        align_population(truth, duplicate)
