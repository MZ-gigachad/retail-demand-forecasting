"""Unit tests for data cleaning and preprocessing pipeline."""
import numpy as np
import pandas as pd
import pytest

from src.preprocessing.cleaning import (
    CleaningLog,
    Quarantine,
    _norm_id,
    add_censoring_flag,
    add_dormant_flag,
    apply_launch_rule,
    cap_outliers,
    clean,
    complete_calendar,
    enforce_consistency,
    fix_negatives,
    handle_duplicates,
    impute_other,
    impute_units,
    standardize_ids,
    validate_dates,
)


@pytest.fixture
def sample_masters():
    """Create minimal mock store and product masters."""
    sm = pd.DataFrame({
        "Store_ID": ["STORE_001", "STORE_002"],
        "City": ["Bangalore", "Mumbai"],
    })
    pm = pd.DataFrame({
        "Product_ID": ["PROD_0001", "PROD_0002"],
        "Category": ["Grocery & Food", "Home & Household"],
        "Department": ["Snacks & Beverages", "Cleaning & Utilities"],
        "Base_Price": [100.0, 200.0],
    })
    return sm, pm


def test_id_normalisation():
    """Verify identifier normalization strips whitespace and pads digits."""
    s = pd.Series([" store_1 ", "STORE_001", "Store-12", "prod 7", "PROD_0042"])
    out_store = _norm_id(s.iloc[:3], "STORE", 3)
    assert out_store.tolist() == ["STORE_001", "STORE_001", "STORE_012"]

    out_prod = _norm_id(s.iloc[3:], "PROD", 4)
    assert out_prod.tolist() == ["PROD_0007", "PROD_0042"]


def test_standardize_ids_with_unknowns(sample_masters):
    """Verify unknown store and product IDs are quarantined."""
    sm, pm = sample_masters
    df = pd.DataFrame({
        "Date": pd.to_datetime(["2020-01-01", "2020-01-01", "2020-01-01"]),
        "Store_ID": ["STORE_001", "STORE_999", "STORE_001"],
        "Product_ID": ["PROD_0001", "PROD_0001", "PROD_9999"],
        "Units_Sold": [5, 10, 15],
    })
    log = CleaningLog()
    q = Quarantine()

    out = standardize_ids(df, sm, pm, log, q)
    assert len(out) == 1
    assert out["Store_ID"].iloc[0] == "STORE_001"
    assert out["Product_ID"].iloc[0] == "PROD_0001"
    assert out["Category"].iloc[0] == "Grocery & Food"

    rejected = q.to_frame()
    assert len(rejected) == 2
    assert set(rejected["reason"]) == {"unknown_store", "unknown_product"}


def test_exact_and_conflicting_duplicates():
    """Verify exact duplicates are dropped and conflicting duplicates keep least nulls."""
    base = {"Date": pd.Timestamp("2020-01-01"), "Store_ID": "STORE_001", "Product_ID": "PROD_0001"}
    df = pd.DataFrame([
        {**base, "Units_Sold": 3, "Price": 10.0, "Revenue": 30.0},
        {**base, "Units_Sold": 3, "Price": 10.0, "Revenue": 30.0},  # Exact duplicate
        {**base, "Units_Sold": 9, "Price": np.nan, "Revenue": np.nan},  # Conflicting key, more nulls
    ])
    log = CleaningLog()
    q = Quarantine()

    out = handle_duplicates(df, log, q)
    assert len(out) == 1
    assert out["Units_Sold"].iloc[0] == 3
    assert out["Price"].iloc[0] == 10.0

    rejected = q.to_frame()
    assert len(rejected) == 1
    assert rejected["reason"].iloc[0] == "conflicting_duplicate"


def test_validate_dates(tmp_path):
    """Verify out-of-range dates and invalid NaT are quarantined."""
    cal = pd.DataFrame({
        "Date": pd.date_range("2020-01-01", "2020-01-10"),
    })
    cal_file = tmp_path / "holidays_india.parquet"
    cal.to_parquet(cal_file, index=False)

    df = pd.DataFrame({
        "Date": ["2020-01-05", "2019-12-31", "2020-01-15", "invalid_date_str"],
        "Store_ID": ["STORE_001"] * 4,
        "Product_ID": ["PROD_0001"] * 4,
        "Units_Sold": [1, 2, 3, 4],
    })
    log = CleaningLog()
    q = Quarantine()

    out, dmin, dmax = validate_dates(df, log, q, calendar_path=cal_file)
    assert len(out) == 1
    assert out["Date"].iloc[0] == pd.Timestamp("2020-01-05")

    rejected = q.to_frame()
    assert len(rejected) == 3
    assert "invalid_date" in rejected["reason"].values
    assert "date_out_of_range" in rejected["reason"].values


def test_launch_rule_prelaunch_and_delisting(tmp_path):
    """Verify pre-launch rows and long delisting gaps are quarantined."""
    dates = pd.date_range("2020-01-01", "2020-12-31", freq="D")  # 366 days
    n = len(dates)
    dmax = pd.Timestamp("2020-12-31")

    # Series 1: Launches on day 10, priced till end
    prices_s1 = [np.nan] * 10 + [50.0] * (n - 10)
    # Series 2: Delisted 50 days before end (> 28 days delist threshold)
    prices_s2 = [50.0] * (n - 50) + [np.nan] * 50

    df1 = pd.DataFrame({
        "Date": dates,
        "Store_ID": "STORE_001",
        "Product_ID": "PROD_0001",
        "Price": prices_s1,
    })
    df2 = pd.DataFrame({
        "Date": dates,
        "Store_ID": "STORE_001",
        "Product_ID": "PROD_0002",
        "Price": prices_s2,
    })
    df = pd.concat([df1, df2], ignore_index=True)

    log = CleaningLog()
    q = Quarantine()
    dropped_csv = tmp_path / "series_dropped.csv"

    out = apply_launch_rule(df, dmax, log, q, series_dropped_path=dropped_csv)
    # s1 should drop first 10 days
    s1_out = out[out["Product_ID"] == "PROD_0001"]
    assert len(s1_out) == n - 10
    assert s1_out["Date"].min() == dates[10]

    # s2 should drop last 50 days
    s2_out = out[out["Product_ID"] == "PROD_0002"]
    assert len(s2_out) == n - 50

    rejected = q.to_frame()
    assert (rejected["reason"] == "prelaunch").sum() == 10
    assert (rejected["reason"] == "delisted_trailing").sum() == 50


def test_launch_rule_short_history_dropped(tmp_path):
    """Verify series with history shorter than min_history_days are dropped."""
    dates = pd.date_range("2020-01-01", "2020-03-01", freq="D")  # ~61 days (< 180 days)
    df = pd.DataFrame({
        "Date": dates,
        "Store_ID": "STORE_001",
        "Product_ID": "PROD_0001",
        "Price": [10.0] * len(dates),
    })
    log = CleaningLog()
    q = Quarantine()
    dropped_csv = tmp_path / "series_dropped.csv"

    out = apply_launch_rule(df, pd.Timestamp("2020-03-01"), log, q, series_dropped_path=dropped_csv)
    assert len(out) == 0
    rejected = q.to_frame()
    assert len(rejected) == len(dates)
    assert (rejected["reason"] == "short_history").all()
    assert dropped_csv.exists()


def test_complete_calendar_gap_filling(sample_masters):
    """Verify missing calendar days are filled with Row_Created = 1."""
    sm, pm = sample_masters
    # 5 days total, with day 3 missing
    dates = [pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-02"),
             pd.Timestamp("2020-01-04"), pd.Timestamp("2020-01-05")]
    df = pd.DataFrame({
        "Date": dates,
        "Store_ID": ["STORE_001"] * 4,
        "Product_ID": ["PROD_0001"] * 4,
        "Units_Sold": [10, 12, 14, 15],
        "Price": [50.0] * 4,
    })
    log = CleaningLog()
    dmax = pd.Timestamp("2020-01-05")

    out = complete_calendar(df, dmax, sm, pm, log)
    assert len(out) == 5
    assert set(out["Date"]) == set(pd.date_range("2020-01-01", "2020-01-05"))

    missing_row = out[out["Date"] == pd.Timestamp("2020-01-03")]
    assert len(missing_row) == 1
    assert missing_row["Row_Created"].iloc[0] == 1
    assert pd.isna(missing_row["Units_Sold"].iloc[0])


def test_fix_negatives():
    """Verify negative units become NaN and non-integers are rounded."""
    df = pd.DataFrame({
        "Units_Sold": [3.0, -2.0, 4.4, 0.0],
        "Price": [10.0, -5.0, 12.0, 15.0],
    })
    log = CleaningLog()
    out = fix_negatives(df, log)

    assert pd.isna(out["Units_Sold"].iloc[1])
    assert out["Negative_Fixed"].tolist() == [0, 1, 0, 0]
    assert out["Units_Sold"].iloc[2] == 4.0
    assert pd.isna(out["Price"].iloc[1])


def test_seasonal_past_imputation_no_future_leakage():
    """Verify seasonal weekday imputation relies strictly on past lags without future leakage."""
    dates = pd.date_range("2020-01-01", "2020-02-15", freq="D")
    units = [5] * len(dates)
    # Set day 28 (which is 4 weeks after day 0) to NaN
    target_idx = 28
    units[target_idx] = np.nan

    df = pd.DataFrame({
        "Date": dates,
        "Store_ID": "STORE_001",
        "Product_ID": "PROD_0001",
        "Units_Sold": units,
    })
    log = CleaningLog()
    out = impute_units(df, log)

    imputed_val = out.loc[target_idx, "Units_Sold"]
    assert imputed_val == 5
    assert out.loc[target_idx, "Units_Imputed"] == 1

    # Leakage check: Mutate future sales (e.g. at target_idx + 7) to 500
    df_leak_test = df.copy()
    df_leak_test.loc[target_idx + 7, "Units_Sold"] = 500
    out_leak = impute_units(df_leak_test, CleaningLog())
    # The imputed value at target_idx must NOT change
    assert out_leak.loc[target_idx, "Units_Sold"] == 5


def test_outlier_capping_and_protection():
    """Verify normal outliers are capped while promotional/festival spikes are protected."""
    dates = pd.date_range("2020-01-01", "2020-03-01", freq="D")
    n = len(dates)
    # Steady demand of ~5 units
    units = [5] * n
    # Spike on day 40 (normal day)
    units[40] = 30
    # Spike on day 50 (promotional day)
    units[50] = 30

    promo = [0] * n
    promo[50] = 1

    df = pd.DataFrame({
        "Date": dates,
        "Store_ID": "STORE_001",
        "Product_ID": "PROD_0001",
        "Units_Sold": units,
        "Promotion": promo,
        "Holiday": [0] * n,
        "Festival_Window": [0] * n,
    })
    log = CleaningLog()
    out = cap_outliers(df, log)

    # Day 40 (regular) should be capped
    assert out.loc[40, "Outlier_Capped"] == 1
    assert out.loc[40, "Units_Sold"] < 30
    assert out.loc[40, "Units_Sold"] > 5  # Above median

    # Day 50 (promotional) should be protected by the 3.0x multiplier
    assert out.loc[50, "Outlier_Capped"] == 0
    assert out.loc[50, "Units_Sold"] == 30


def test_censoring_and_dormant_flags():
    """Verify Possible_Censored and Dormant_Flag detection."""
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    df = pd.DataFrame({
        "Date": dates,
        "Store_ID": "STORE_001",
        "Product_ID": "PROD_0001",
        "Inventory": [10.0, 0.0, 0.0, 5.0] + [10.0] * 96,
        "Units_Sold": [2, 0, 0, 1] + [0] * 96,  # Note run of 96 zeros at the end
    })

    out = add_censoring_flag(df)
    # On day index 2: prior inventory was 0.0 and units was 0 -> Possible_Censored = 1
    assert out.loc[2, "Possible_Censored"] == 1
    assert out.loc[0, "Possible_Censored"] == 0

    out = add_dormant_flag(out)
    # Consecutive zero run >= 90 days flags Dormant_Flag = 1
    assert out.loc[99, "Dormant_Flag"] == 1
    assert out.loc[10, "Dormant_Flag"] == 0


def test_enforce_consistency():
    """Verify Revenue recomputation and arithmetic invariant assertions."""
    df = pd.DataFrame({
        "Date": pd.date_range("2020-01-01", periods=3),
        "Store_ID": ["STORE_001"] * 3,
        "Product_ID": ["PROD_0001"] * 3,
        "Units_Sold": [10, 5, 0],
        "Price": [12.50, 20.00, 15.00],
        "Revenue": [999.0, 100.0, 0.0],  # 999.0 is deliberate mismatch
        "Discount_Pct": [0.10, 0.02, 1.5],  # 1.5 needs clipping
        "Promotion": [0, 1, 0],
        "Inventory": [50.0, 40.0, 30.0],
        "Holiday": [0, 0, 1],
        "Festival_Window": [0, 0, 0],
    })
    log = CleaningLog()
    out = enforce_consistency(df, log)

    assert out.loc[0, "Revenue"] == 125.00
    assert out.loc[2, "Discount_Pct"] == 1.00
    assert out.loc[0, "Promotion"] == 1  # 0.10 >= 0.05
    assert out.loc[1, "Promotion"] == 0  # 0.02 < 0.05


def test_row_ledger_balance(sample_masters):
    """Verify the pipeline strict row ledger conservation on synthetic data."""
    sm, pm = sample_masters
    # 200 days of valid synthetic observations ending at authoritative dmax
    dates = pd.date_range(end="2016-05-22", periods=200, freq="D")
    df = pd.DataFrame({
        "Date": dates,
        "Store_ID": "STORE_001",
        "Product_ID": "PROD_0001",
        "Category": "Grocery & Food",
        "Price": [50.0] * 200,
        "Promotion": [0] * 200,
        "Holiday": [0] * 200,
        "Temperature": [25.0] * 200,
        "Rainfall_mm": [2.0] * 200,
        "Inventory": [100.0] * 200,
        "Units_Sold": [5] * 200,
        "Revenue": [250.0] * 200,
    })

    out, rejected, log = clean(df, sm, pm)
    assert len(out) == 200
    assert len(rejected) == 0
    assert len(df) - len(rejected) + int(out["Row_Created"].sum()) == len(out)


def test_cleaning_idempotency(sample_masters):
    """Verify clean() on clean output produces identical row count and values."""
    sm, pm = sample_masters
    dates = pd.date_range(end="2016-05-22", periods=200, freq="D")
    df = pd.DataFrame({
        "Date": dates,
        "Store_ID": "STORE_001",
        "Product_ID": "PROD_0001",
        "Category": "Grocery & Food",
        "Price": [50.0] * 200,
        "Promotion": [0] * 200,
        "Holiday": [0] * 200,
        "Temperature": [25.0] * 200,
        "Rainfall_mm": [2.0] * 200,
        "Inventory": [100.0] * 200,
        "Units_Sold": [5] * 200,
        "Revenue": [250.0] * 200,
    })
    out1, rej1, _ = clean(df, sm, pm)
    out2, rej2, _ = clean(out1, sm, pm)
    assert len(out1) == len(out2)
    assert len(rej2) == 0
    pd.testing.assert_series_equal(out1["Units_Sold"], out2["Units_Sold"])
    pd.testing.assert_series_equal(out1["Revenue"], out2["Revenue"])

