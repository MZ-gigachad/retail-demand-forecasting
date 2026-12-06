import pandas as pd

from src.models.prophet_tuning import (
    VARIANTS,
    active_regressors,
    festival_dates,
    select_winner,
)


def test_constant_regressors_removed():
    data = pd.DataFrame({
        "a": [1, 1, 1],
        "b": [1, 2, 3],
    })

    assert active_regressors(data, ["a", "b"]) == ["b"]


def test_festival_window():
    holidays = pd.DataFrame({
        "ds": [pd.Timestamp("2015-01-15")],
        "lower_window": [-6],
        "upper_window": [2],
    })

    dates = festival_dates(holidays)

    assert len(dates) == 9
    assert min(dates) == pd.Timestamp("2015-01-09")
    assert max(dates) == pd.Timestamp("2015-01-17")


def test_nonfestival_holiday_excluded():
    holidays = pd.DataFrame({
        "ds": [pd.Timestamp("2015-01-26")],
        "lower_window": [0],
        "upper_window": [0],
    })

    assert festival_dates(holidays) == set()


def test_no_double_counting_festivals():
    assert VARIANTS["V3"]["holidays"] is False
    assert VARIANTS["V3"]["regressors"] == ["festival_window"]


def test_conditional_variants_excluded():
    table = pd.DataFrame({
        "variant": ["V1", "V6", "V7"],
        "conditional": [True, False, False],
        "selection_score": [0.01, 0.2, 0.15],
        "MAE": [1, 2, 2],
        "abs_bias": [0, 0, 0],
    })

    assert select_winner(table) == "V7"


def test_prefer_baseline_within_tolerance():
    table = pd.DataFrame({
        "variant": ["V6", "V7"],
        "conditional": [False, False],
        "selection_score": [0.1005, 0.1],
        "MAE": [2, 2],
        "abs_bias": [0, 0],
    })

    assert select_winner(table) == "V6"


def test_all_variants_present():
    assert len(VARIANTS) == 9


def test_primary_regressors_calendar_only():
    for spec in VARIANTS.values():
        if not spec["conditional"]:
            assert set(spec["regressors"]) <= {"festival_window"}
