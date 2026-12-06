import pandas as pd
import pytest

from src.evaluation.backtest import (
    add_lead_time,
    aggregate_forecasts,
    attach_truth,
    block_calendar,
    bucket_h,
    build_rolling_index,
    lead_bucket,
    load_truth,
    make_blocks,
    score,
    skill_score,
    split_blocks,
    totals_30d,
    validate_forecast_keys,
)


def test_validation_blocks():
    blocks = split_blocks("val")
    calendar = block_calendar(blocks)

    assert len(blocks) == 4
    assert len(calendar) == 120
    assert calendar["Date"].is_unique
    assert calendar["Date"].min() == pd.Timestamp("2015-05-22")
    assert calendar["Date"].max() == pd.Timestamp("2015-09-18")


def test_test_blocks():
    blocks = split_blocks("test")
    calendar = block_calendar(blocks)

    assert len(blocks) == 8
    assert len(calendar) == 240
    assert calendar["Date"].is_unique
    assert calendar["Date"].min() == pd.Timestamp("2015-09-19")
    assert calendar["Date"].max() == pd.Timestamp("2016-05-15")


def test_exact_block_boundaries():
    blocks = split_blocks("val")

    assert blocks[0]["origin"] == pd.Timestamp("2015-05-21")
    assert blocks[0]["end"] == pd.Timestamp("2015-06-20")
    assert blocks[1]["origin"] == blocks[0]["end"]

    for b in blocks:
        assert (b["end"] - b["origin"]).days == 30


def test_lead_time_boundaries():
    blocks = split_blocks("val")

    fc = pd.DataFrame({
        "Date": [
            "2015-05-22",
            "2015-06-20",
            "2015-06-21",
        ]
    })

    result = add_lead_time(fc, blocks)

    assert result["lead_time"].tolist() == [1, 30, 1]
    assert result["block"].tolist() == [0, 0, 1]


@pytest.mark.parametrize(
    "lead,bucket,horizon",
    [
        (1, "1-7", 7),
        (7, "1-7", 7),
        (8, "8-14", 14),
        (14, "8-14", 14),
        (15, "15-30", 30),
        (30, "15-30", 30),
    ],
)
def test_horizon_mapping(lead, bucket, horizon):
    assert lead_bucket(lead) == bucket
    assert bucket_h(lead) == horizon


@pytest.mark.parametrize("lead", [0, -1, 31, 1.5, True])
def test_invalid_lead_time(lead):
    with pytest.raises(ValueError):
        lead_bucket(lead)


def test_partial_block_rejected():
    with pytest.raises(ValueError):
        make_blocks("2024-01-01", "2024-01-31")


def test_reversed_period_rejected():
    with pytest.raises(ValueError):
        make_blocks("2024-02-01", "2024-01-01")


def test_invalid_split():
    with pytest.raises(ValueError):
        split_blocks("train")


def test_outside_schedule_rejected():
    fc = pd.DataFrame({"Date": ["2015-05-21"]})

    with pytest.raises(ValueError):
        add_lead_time(fc, split_blocks("val"))


def test_wrong_origin_rejected():
    fc = pd.DataFrame({
        "Date": ["2015-05-22"],
        "origin": ["2015-05-20"],
    })

    with pytest.raises(ValueError, match="origin"):
        add_lead_time(fc, split_blocks("val"))


def test_wrong_horizon_rejected():
    fc = pd.DataFrame({
        "Date": ["2015-05-22"],
        "h_model": [30],
    })

    with pytest.raises(ValueError, match="h_model"):
        add_lead_time(fc, split_blocks("val"))


def test_metadata_is_idempotent():
    fc = pd.DataFrame({"Date": ["2015-05-22"]})

    first = add_lead_time(fc, split_blocks("val"))
    second = add_lead_time(first, split_blocks("val"))

    pd.testing.assert_frame_equal(first, second)


def test_duplicate_keys_rejected():
    fc = pd.DataFrame({
        "Date": ["2015-05-22"] * 2,
        "Store_ID": ["S1"] * 2,
        "Product_ID": ["P1"] * 2,
    })

    with pytest.raises(ValueError, match="Duplicate"):
        validate_forecast_keys(fc)


def test_null_keys_rejected():
    fc = pd.DataFrame({
        "Date": ["2015-05-22"],
        "Store_ID": ["S1"],
        "Product_ID": [None],
    })

    with pytest.raises(ValueError, match="Null"):
        validate_forecast_keys(fc)


def test_aggregate_keys():
    fc = pd.DataFrame({
        "Date": ["2015-05-22"],
        "unique_id": ["total"],
        "level": ["total"],
    })

    assert len(validate_forecast_keys(fc, aggregated=True)) == 1


def test_overlapping_blocks_rejected():
    blocks = split_blocks("val")

    with pytest.raises(ValueError, match="Overlapping"):
        block_calendar([blocks[0], blocks[0]])




@pytest.fixture
def scoring_data():
    dates = pd.date_range("2015-05-22", periods=30)

    truth = pd.DataFrame([
        {
            "Date": date,
            "Store_ID": "S1",
            "Product_ID": product,
            "Category": "Food",
            "split": "val",
            "y_raw": value,
            "y_clean": value,
            "Row_Created": 0,
            "Units_Imputed": 0,
            "Negative_Fixed": 0,
        }
        for date in dates
        for product, value in [("P1", 2), ("P2", 3)]
    ])

    index = add_lead_time(
        truth[["Date", "Store_ID", "Product_ID", "split"]],
        split_blocks("val"),
    )

    forecast = truth[
        ["Date", "Store_ID", "Product_ID", "y_raw"]
    ].rename(columns={"y_raw": "pred"})

    return forecast, truth, index


def test_perfect_forecast(scoring_data):
    fc, truth, index = scoring_data
    result = score(attach_truth(fc, truth, index))

    assert result["MAE"] == 0
    assert result["WMAPE"] == 0
    assert result["RMSE"] == 0
    assert result["Bias"] == 0


def test_positive_bias(scoring_data):
    fc, truth, index = scoring_data
    fc["pred"] += 1

    result = score(attach_truth(fc, truth, index))

    assert result["Bias"] == 1
    assert result["MAE"] == 1
    assert result["WMAPE"] == pytest.approx(0.4)


def test_scoring_order_invariance(scoring_data):
    fc, truth, index = scoring_data

    a = attach_truth(fc, truth, index)
    b = attach_truth(
        fc.sample(frac=1, random_state=42),
        truth,
        index,
    )

    pd.testing.assert_frame_equal(a, b)


def test_missing_prediction_rejected(scoring_data):
    fc, truth, index = scoring_data

    with pytest.raises(ValueError, match="Missing required predictions"):
        attach_truth(fc.iloc[:-1], truth, index)


def test_missing_truth_rejected(scoring_data):
    fc, truth, index = scoring_data

    with pytest.raises(ValueError, match="Missing required truth"):
        attach_truth(fc, truth.iloc[:-1], index)


def test_negative_prediction_rejected(scoring_data):
    fc, truth, index = scoring_data
    fc.loc[0, "pred"] = -1

    with pytest.raises(ValueError, match="Invalid values"):
        attach_truth(fc, truth, index)


def test_invalid_interval_rejected(scoring_data):
    fc, truth, index = scoring_data

    fc["pred_lo"] = fc["pred"] + 1
    fc["pred_hi"] = fc["pred"] + 2

    with pytest.raises(ValueError, match="Invalid prediction intervals"):
        attach_truth(fc, truth, index)


def test_complete_30_day_totals(scoring_data):
    fc, truth, index = scoring_data

    totals = totals_30d(attach_truth(fc, truth, index))

    assert len(totals) == 2
    assert totals["n_days"].eq(30).all()
    assert sorted(totals["y_raw"].tolist()) == [60, 90]


def test_partial_totals_excluded(scoring_data):
    fc, truth, index = scoring_data
    attached = attach_truth(fc, truth, index)

    totals = totals_30d(attached.iloc[1:])

    assert len(totals) == 1


@pytest.mark.parametrize(
    "level",
    ["total", "category", "store", "store_category"],
)
def test_hierarchy_reconciliation(scoring_data, level):
    fc, truth, index = scoring_data

    result = aggregate_forecasts(
        attach_truth(fc, truth, index),
        level,
    )

    assert result["y_raw"].sum() == 150
    assert result["pred"].sum() == 150
    assert result["n_series"].sum() == 60


def test_skill_score():
    assert skill_score(0.8, 1.0) == pytest.approx(0.2)


def test_test_truth_locked(tmp_path, monkeypatch):
    monkeypatch.delenv("ALLOW_TEST_SCORING", raising=False)
    with pytest.raises(PermissionError):
        load_truth("test", audit_path=tmp_path / "access.csv")


def test_test_scoring_locked(scoring_data, tmp_path, monkeypatch):
    monkeypatch.delenv("ALLOW_TEST_SCORING", raising=False)
    fc, truth, index = scoring_data

    index["split"] = "test"

    with pytest.raises(PermissionError):
        attach_truth(
            fc, truth, index,
            audit_path=tmp_path / "access.csv",
        )


def test_rolling_index_complete_windows(scoring_data):
    _, truth, _ = scoring_data

    series = pd.DataFrame({
        "series_idx": [0, 1],
        "Store_ID": ["S1", "S1"],
        "Product_ID": ["P1", "P2"],
    })

    samples = pd.DataFrame({
        "series_idx": [0, 1],
        "origin_date": ["2015-05-21", "2015-05-21"],
        "origin_pos": [100, 100],
        "split": ["val", "val"],
    })

    result = build_rolling_index(
        truth, series, samples, split_blocks("val")
    )

    assert len(result) == 60
    assert result["lead_time"].between(1, 30).all()

    partial = build_rolling_index(
        truth.iloc[1:], series, samples, split_blocks("val")
    )

    assert len(partial) == 30



def test_truth_owned_metadata_rejected(scoring_data):
    fc, truth, index = scoring_data
    fc["Category"] = "Incorrect"

    with pytest.raises(ValueError, match="truth-owned"):
        attach_truth(fc, truth, index)


def test_future_information_cutoff_rejected(scoring_data):
    fc, truth, index = scoring_data
    fc["forecast_origin"] = pd.Timestamp("2015-05-22")

    with pytest.raises(ValueError, match="cutoff"):
        attach_truth(fc, truth, index)


def test_earlier_information_cutoff_allowed(scoring_data):
    fc, truth, index = scoring_data
    fc["forecast_origin"] = pd.Timestamp("2015-05-20")

    result = attach_truth(fc, truth, index)

    assert len(result) == 60
