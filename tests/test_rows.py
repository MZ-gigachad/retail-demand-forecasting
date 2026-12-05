
import pandas as pd
import pytest

from src.datasets.rows import (
    REQUIRED_HISTORY,
    build_eval_index,
    evaluation_policy,
    train_mask,
)


@pytest.fixture
def split_cfg():

    return {
        "train_end": "2020-06-30",
        "val_start": "2020-07-01",
        "val_end": "2020-10-31",
        "test_start": "2020-11-01",
        "test_end": "2021-02-28",
        "min_history_for_eval": 90,
    }


@pytest.fixture
def frame():

    df = pd.DataFrame({
        "Date": pd.to_datetime([
            "2020-06-01",
            "2020-07-01",
            "2020-08-01",
            "2020-08-02",
            "2020-08-03",
            "2020-08-04",
            "2020-11-01",
            "2021-03-01",
        ]),
        "Store_ID": "S1",
        "Product_ID": "P1",
        "series_age_days": 150,
        "Units_Sold": 5,
        "Units_Sold_Raw": 5,
        "Row_Created": 0,
        "Units_Imputed": 0,
        "Negative_Fixed": 0,
    })

    for col in REQUIRED_HISTORY:
        df[col] = 1.0

    df.loc[3, "series_age_days"] = 30
    df.loc[4, "Units_Imputed"] = 1
    df.loc[5, "lag_28"] = float("nan")

    return df


def test_training_mask(frame, split_cfg):

    mask = train_mask(frame, split_cfg, 30)

    assert mask.sum() == 1
    assert mask.iloc[0]


def test_eval_policy(frame, split_cfg):

    mask, reason = evaluation_policy(frame, split_cfg)

    assert mask.sum() == 2

    assert reason.tolist() == [
        "outside_eval_split",
        "origin_before_fit_cutoff",
        "eligible",
        "insufficient_history",
        "repaired_target",
        "missing_history_features",
        "eligible",
        "lookahead_trim",
    ]


def test_eval_index(frame, split_cfg):

    index, ledger = build_eval_index(
        frame,
        split_cfg,
    )

    assert len(index) == 2
    assert index["split"].tolist() == ["val", "test"]

    assert ledger.to_numpy().sum() == len(frame)


def test_duplicate_keys_rejected(frame, split_cfg):

    duplicate = pd.concat(
        [frame, frame.iloc[:1]],
        ignore_index=True,
    )

    with pytest.raises(ValueError):
        evaluation_policy(duplicate, split_cfg)


def test_invalid_target(frame, split_cfg):

    frame.loc[2, "Units_Sold_Raw"] = -1

    mask, reason = evaluation_policy(frame, split_cfg)

    assert not mask.iloc[2]
    assert reason.iloc[2] == "invalid_raw_target"


def test_warmup(frame, split_cfg):

    frame.loc[0, "series_age_days"] = 40

    assert train_mask(frame, split_cfg, 7).iloc[0]
    assert not train_mask(frame, split_cfg, 30).iloc[0]
