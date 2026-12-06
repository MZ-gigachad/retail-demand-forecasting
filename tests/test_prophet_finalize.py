import pandas as pd
import pytest

from src.datasets.prophet_finalize import (
    normalize_holidays,
    select_eligible_series,
)


@pytest.fixture
def selection_data():
    eligible = pd.DataFrame({
        "Store_ID": ["S1"] * 4,
        "Product_ID": ["P1", "P2", "P3", "P4"],
        "demand_class": [
            "smooth", "smooth", "erratic", "lumpy"
        ],
        "abc_class": ["A", "A", "B", "C"],
    })

    original = eligible.iloc[[0, 2]].copy()

    original.loc[
        original["Product_ID"].eq("P1"),
        "Product_ID",
    ] = "P0"

    return original, eligible


def test_eligible_original_preserved(selection_data):
    original, eligible = selection_data

    result = select_eligible_series(
        original, eligible, size=2
    )

    assert "P3" in result["Product_ID"].tolist()


def test_matching_stratum_replacement(selection_data):
    original, eligible = selection_data

    result = select_eligible_series(
        original, eligible, size=2
    )

    assert set(result["Product_ID"]) == {"P1", "P3"}


def test_selection_deterministic(selection_data):
    original, eligible = selection_data

    first = select_eligible_series(
        original, eligible, size=2
    )

    second = select_eligible_series(
        original,
        eligible.sample(frac=1, random_state=42),
        size=2,
    )

    pd.testing.assert_frame_equal(first, second)


def test_insufficient_series_rejected(selection_data):
    original, eligible = selection_data

    with pytest.raises(ValueError, match="Insufficient"):
        select_eligible_series(
            original, eligible, size=5
        )


def test_holiday_aliases():
    holidays = pd.DataFrame({
        "ds": pd.to_datetime([
            "2014-10-06", "2015-09-25"
        ]),
        "holiday": ["Bakrid", "Eid al-Adha"],
        "lower_window": [0, 0],
        "upper_window": [0, 0],
    })

    result = normalize_holidays(holidays)

    assert result["holiday"].nunique() == 1
    assert result["holiday"].eq("Eid al-Adha").all()
    assert set(result["ds"]) == set(holidays["ds"])


def test_holiday_windows_preserved():
    holidays = pd.DataFrame({
        "ds": pd.to_datetime(["2015-10-02"]),
        "holiday": ["Mahatma Gandhi Jayanti"],
        "lower_window": [-1],
        "upper_window": [2],
    })

    result = normalize_holidays(holidays)

    assert result.iloc[0]["holiday"] == "Gandhi Jayanti"
    assert result.iloc[0]["lower_window"] == -1
    assert result.iloc[0]["upper_window"] == 2


def test_conflicting_holiday_windows_rejected():
    holidays = pd.DataFrame({
        "ds": pd.to_datetime(["2015-09-25"] * 2),
        "holiday": ["Bakrid", "Eid al-Adha"],
        "lower_window": [0, -1],
        "upper_window": [0, 0],
    })

    with pytest.raises(ValueError, match="Conflicting"):
        normalize_holidays(holidays)
