
import numpy as np
import pandas as pd

from src.datasets.lstm_data import (
    OUT_LEN,
    SEQ_LEN,
    build_sample_index,
)


def fixture_data():

    dates = pd.date_range(
        "2020-01-01",
        periods=400,
        freq="D",
    )

    valid = np.ones(len(dates), dtype=bool)

    split = {
        "train_end": dates[199],
        "val_start": dates[200],
        "val_end": dates[299],
        "test_start": dates[300],
        "test_end": dates[399],
    }

    return dates, valid, split


def test_window_boundaries():

    dates, valid, split = fixture_data()

    samples = build_sample_index(
        dates, valid, split
    )

    assert np.all(
        samples["train"] + OUT_LEN <= 199
    )

    assert np.all(samples["val"] >= 199)

    assert np.all(
        samples["val"] + OUT_LEN <= 299
    )

    assert np.all(samples["test"] >= 299)

    assert np.all(
        samples["test"] + OUT_LEN <= 399
    )


def test_history_length():

    dates, valid, split = fixture_data()

    samples = build_sample_index(
        dates, valid, split
    )

    for origins in samples.values():

        assert np.all(origins >= SEQ_LEN - 1)


def test_training_stride():

    dates, valid, split = fixture_data()

    samples = build_sample_index(
        dates, valid, split
    )

    assert np.all(
        np.diff(samples["train"]) == 7
    )


def test_evaluation_stride():

    dates, valid, split = fixture_data()

    samples = build_sample_index(
        dates, valid, split
    )

    assert np.all(np.diff(samples["val"]) == 1)
    assert np.all(np.diff(samples["test"]) == 1)


def test_invalid_target_window():

    dates, valid, split = fixture_data()

    valid[250] = False

    samples = build_sample_index(
        dates, valid, split
    )

    origins = samples["val"]

    assert not np.any(
        (origins < 250)
        & (origins + OUT_LEN >= 250)
    )


def test_short_series():

    dates, valid, split = fixture_data()

    samples = build_sample_index(
        dates[:50],
        valid[:50],
        split,
    )

    assert all(
        len(origins) == 0
        for origins in samples.values()
    )
