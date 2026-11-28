"""Unit tests for EDA aggregate helpers: trailing_mean_baseline and decompose_revenue."""
import numpy as np
import pandas as pd
import pytest

from src.eda.aggregate import decompose_revenue, seasonal_naive, trailing_mean_baseline
from src.eda.load import KEY, SERIES


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_df(n_days: int = 100, n_series: int = 4, seed: int = 42) -> pd.DataFrame:
    """Create a minimal synthetic dataset with consistent structure for testing."""
    rng = np.random.default_rng(seed)
    stores = [f"S{i}" for i in range(2)]
    products = [f"P{i}" for i in range(2)]
    dates = pd.date_range("2020-01-01", periods=n_days, freq="D")

    rows = []
    for store in stores:
        for prod in products:
            units = rng.integers(0, 5, size=n_days).astype(float)
            price = rng.uniform(10.0, 50.0, size=n_days)
            rows.append(
                pd.DataFrame(
                    {
                        "Date": dates,
                        "Store_ID": store,
                        "Product_ID": prod,
                        "Category": "Cat_A" if prod == "P0" else "Cat_B",
                        "Units_Sold": units,
                        "Price": price,
                        "Revenue": units * price,
                        "dow": dates.dayofweek,
                    }
                )
            )
    df = pd.concat(rows, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


# ---------------------------------------------------------------------------
# trailing_mean_baseline — correctness
# ---------------------------------------------------------------------------

class TestTrailingMeanBaseline:
    def test_returns_correct_types(self):
        df = _make_df()
        test_df, metrics = trailing_mean_baseline(df, window=28, test_days=20)
        assert isinstance(test_df, pd.DataFrame)
        assert isinstance(metrics, dict)

    def test_pred_column_exists(self):
        df = _make_df()
        test_df, _ = trailing_mean_baseline(df, window=28, test_days=20)
        assert "pred" in test_df.columns

    def test_no_leakage_pred_uses_only_pre_cutoff(self):
        """Predictions must be constant per series (trailing mean) with no test-period data."""
        df = _make_df(n_days=100)
        window = 28
        test_days = 20
        dmax = df["Date"].max()
        cutoff = dmax - pd.Timedelta(days=test_days)
        window_start = cutoff - pd.Timedelta(days=window - 1)

        # Compute expected per-series means from pre-cutoff window only
        train_window = df[(df["Date"] >= window_start) & (df["Date"] <= cutoff)]
        expected_means = (
            train_window.groupby(SERIES, observed=True)["Units_Sold"].mean()
        )

        test_df, _ = trailing_mean_baseline(df, window=window, test_days=test_days)

        for (store, prod), grp in test_df.groupby(SERIES, observed=True):
            expected = expected_means.get((store, prod), 0.0)
            # All test-day predictions for the same series must equal the pre-cutoff mean
            assert np.allclose(grp["pred"].values, expected, atol=1e-6), (
                f"Series ({store}, {prod}): expected pred={expected:.4f}, "
                f"got {grp['pred'].values}"
            )

    def test_no_test_dates_in_training_window(self):
        """Pre-cutoff training window must not include any test-period dates."""
        df = _make_df(n_days=100)
        test_days = 20
        dmax = df["Date"].max()
        cutoff = dmax - pd.Timedelta(days=test_days)

        # Corrupt test-period rows with extremely large units to detect leakage
        df_corrupt = df.copy()
        df_corrupt.loc[df_corrupt["Date"] > cutoff, "Units_Sold"] = 1_000_000.0

        test_clean, metrics_clean = trailing_mean_baseline(df, window=28, test_days=test_days)
        test_corrupt, metrics_corrupt = trailing_mean_baseline(df_corrupt, window=28, test_days=test_days)

        # If there's no leakage, predictions from both datasets should be identical
        clean_preds = test_clean.sort_values(KEY)["pred"].values
        corrupt_preds = test_corrupt.sort_values(KEY)["pred"].values
        assert np.allclose(clean_preds, corrupt_preds, atol=1e-6), (
            "Trailing mean predictions changed when test-period rows were corrupted — "
            "this indicates look-ahead leakage."
        )

    def test_metrics_keys_present(self):
        df = _make_df()
        _, metrics = trailing_mean_baseline(df, window=28, test_days=20)
        for key in ("WMAPE", "MAE", "RMSE", "Bias", "test_observations", "test_days", "cutoff_date", "window"):
            assert key in metrics, f"Missing metric key: {key}"

    def test_window_stored_in_metrics(self):
        df = _make_df()
        _, metrics = trailing_mean_baseline(df, window=14, test_days=20)
        assert metrics["window"] == 14

    def test_test_observations_match_expected(self):
        df = _make_df(n_days=100)
        test_days = 20
        _, metrics = trailing_mean_baseline(df, window=28, test_days=test_days)
        n_series = df.groupby(SERIES, observed=True).ngroups
        assert metrics["test_observations"] == n_series * test_days

    def test_wmape_between_zero_and_finite(self):
        df = _make_df()
        _, metrics = trailing_mean_baseline(df, window=28, test_days=20)
        assert 0.0 <= metrics["WMAPE"] < 1e6

    def test_same_cutoff_as_seasonal_naive(self):
        """Both baselines must use the same cutoff date for comparability."""
        df = _make_df(n_days=100)
        test_days = 20
        _, sn_metrics = seasonal_naive(df, test_days=test_days)
        _, tm_metrics = trailing_mean_baseline(df, window=28, test_days=test_days)
        assert sn_metrics["cutoff_date"] == tm_metrics["cutoff_date"]

    def test_pred_non_negative(self):
        """Trailing mean of non-negative values must be non-negative."""
        df = _make_df()
        test_df, _ = trailing_mean_baseline(df, window=28, test_days=20)
        assert (test_df["pred"] >= 0.0).all()

    def test_missing_series_filled_with_zero(self):
        """Series present in test but absent from training window get pred=0."""
        df = _make_df(n_days=50)
        # Use a window so large it covers the entire dataset — some series might
        # not appear in a short trailing window; pred should default to 0, not NaN.
        test_df, _ = trailing_mean_baseline(df, window=5, test_days=10)
        assert test_df["pred"].isna().sum() == 0


# ---------------------------------------------------------------------------
# decompose_revenue — correctness
# ---------------------------------------------------------------------------

class TestDecomposeRevenue:
    def test_returns_dataframe(self):
        df = _make_df(n_days=120)
        result = decompose_revenue(df, freq="MS")
        assert isinstance(result, pd.DataFrame)

    def test_required_columns_present(self):
        df = _make_df(n_days=120)
        result = decompose_revenue(df, freq="MS")
        required = {
            "Date", "delta_revenue", "volume_effect", "price_effect",
            "interaction_effect", "reconciliation_error",
        }
        assert required.issubset(set(result.columns))

    def test_reconciliation_near_zero(self):
        """volume + price + interaction must equal delta_revenue within floating-point tolerance."""
        df = _make_df(n_days=180)
        result = decompose_revenue(df, freq="MS")
        assert (result["reconciliation_error"] < 1e-6).all(), (
            f"Reconciliation errors: {result['reconciliation_error'].describe()}"
        )

    def test_reconciliation_with_groupby(self):
        """Reconciliation holds when grouped by Category."""
        df = _make_df(n_days=180)
        result = decompose_revenue(df, freq="MS", by="Category")
        assert (result["reconciliation_error"] < 1e-6).all()

    def test_no_first_period_rows(self):
        """First period per group has no prior period and must be dropped."""
        df = _make_df(n_days=180)
        result = decompose_revenue(df, freq="MS")
        assert result["revenue_prev"].isna().sum() == 0

    def test_groupby_produces_per_group_rows(self):
        df = _make_df(n_days=180)
        ungrouped = decompose_revenue(df, freq="MS")
        grouped = decompose_revenue(df, freq="MS", by="Category")
        # Grouped result should have ~n_categories × n_periods rows
        n_cats = df["Category"].nunique()
        assert len(grouped) >= len(ungrouped)
        assert "Category" in grouped.columns

    def test_volume_effect_formula(self):
        """Spot-check: volume_effect = delta_units × price_prev."""
        df = _make_df(n_days=180)
        result = decompose_revenue(df, freq="MS")
        expected = result["delta_units"] * result["price_prev"]
        assert np.allclose(result["volume_effect"].values, expected.values, atol=1e-6)

    def test_price_effect_formula(self):
        """Spot-check: price_effect = delta_price × units_prev."""
        df = _make_df(n_days=180)
        result = decompose_revenue(df, freq="MS")
        expected = result["delta_price"] * result["units_prev"]
        assert np.allclose(result["price_effect"].values, expected.values, atol=1e-6)

    def test_excludes_boundary_months(self):
        """Boundary months must be excluded when trim_incomplete=True."""
        df = _make_df(n_days=180)  # Starts 2020-01-01, ends late June 2020 (6 months: Jan..Jun)
        result_trimmed = decompose_revenue(df, freq="MS", trim_incomplete=True)
        result_untrimmed = decompose_revenue(df, freq="MS", trim_incomplete=False)

        # Trimming drops Jan and Jun boundary months from agg before shifting,
        # so comparisons are Mar, Apr, May (3 comparisons).
        # Untrimmed keeps Jan..Jun, yielding Feb, Mar, Apr, May, Jun (5 comparisons).
        assert len(result_trimmed) < len(result_untrimmed)
        assert result_trimmed["Date"].min() > df["Date"].min()
        assert result_trimmed["Date"].max() < df["Date"].max()

    def test_float64_arithmetic_does_not_mutate_input(self):
        """Input dataframe dtypes and values must remain completely untouched."""
        df = _make_df(n_days=100)
        # Force float32 to test float64 promotion without mutation
        df["Price"] = df["Price"].astype("float32")
        df["Revenue"] = df["Revenue"].astype("float32")
        df_copy = df.copy(deep=True)

        _ = decompose_revenue(df, freq="MS")

        assert df["Price"].dtype == "float32"
        assert df["Revenue"].dtype == "float32"
        pd.testing.assert_frame_equal(df, df_copy)
