
import pandas as pd
import pytest

from src.datasets.split import (
    assign_split,
    make_cv_folds,
    origin_eligible,
    propose_split,
    validate_split,
)


def test_proposed_split():
    s = propose_split("2016-05-22")

    expected = {
        "train_end": "2015-05-21",
        "val_start": "2015-05-22",
        "val_end": "2015-09-18",
        "test_start": "2015-09-19",
        "test_end": "2016-05-15",
    }

    assert s == {
        k: pd.Timestamp(v) for k, v in expected.items()
    }


def test_split_boundaries():
    s = propose_split("2016-05-22")

    dates = pd.Series(pd.to_datetime([
        "2015-05-21",
        "2015-05-22",
        "2015-09-18",
        "2015-09-19",
        "2016-05-15",
        "2016-05-16",
    ]))

    assert assign_split(dates, s).tolist() == [
        "train", "val", "val",
        "test", "test", "excluded",
    ]


def test_cv_folds():
    end = pd.Timestamp("2015-05-21")
    folds = make_cv_folds(end)

    assert len(folds) == 3
    assert folds[-1]["val_end"] == end

    for fold in folds:
        assert fold["train_end"] < fold["val_start"]
        assert fold["val_end"] <= end

        assert (
            fold["val_end"] - fold["val_start"]
        ).days + 1 == 60

    for a, b in zip(folds, folds[1:]):
        assert a["val_end"] < b["val_start"]
        assert a["train_end"] < b["train_end"]


@pytest.mark.parametrize("h", [7, 14, 30])
def test_forecast_origin_boundary(h):
    end = pd.Timestamp("2015-05-21")

    dates = pd.Series([
        end + pd.Timedelta(days=h-1),
        end + pd.Timedelta(days=h),
        end + pd.Timedelta(days=h+1),
    ])

    assert origin_eligible(
        dates, h, end
    ).tolist() == [False, True, True]


def test_invalid_split():
    s = propose_split("2016-05-22")
    s["val_start"] = s["train_end"]

    with pytest.raises(ValueError):
        validate_split(s)


def test_missing_target_date():
    s = propose_split("2016-05-22")

    with pytest.raises(ValueError):
        assign_split(pd.Series([pd.NaT]), s)
