"""Aggregation, classification, and statistical helpers for retail EDA."""
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.eda.load import KEY, SERIES


def agg_by(
    df: pd.DataFrame,
    freq: str = "D",
    by: Optional[str] = None,
    trim_incomplete: bool = True,
) -> pd.DataFrame:
    """Aggregate units, revenue, price, and promotion share by frequency and group."""
    keys: List[Union[pd.Grouper, str]] = [pd.Grouper(key="Date", freq=freq)]
    if by:
        keys.append(by)

    grouped = (
        df.groupby(keys, observed=True)
        .agg(
            units=("Units_Sold", "sum"),
            revenue=("Revenue", "sum"),
            avg_price=("Price", "mean"),
            promo_share=("Promotion", "mean"),
            active_series=("Product_ID", "count"),
        )
        .reset_index()
    )

    if trim_incomplete and freq.upper() in ("W", "M", "MS", "W-SUN"):
        # Drop first and last periods if they represent incomplete calendar intervals
        if len(grouped) > 2:
            grouped = grouped.iloc[1:-1].reset_index(drop=True)

    return grouped


def pareto(
    df: pd.DataFrame,
    by: str = "Product_ID",
    value: str = "Revenue",
) -> pd.DataFrame:
    """Calculate cumulative concentration and assign ABC Pareto classes."""
    tbl = (
        df.groupby(by, observed=True)[value]
        .sum()
        .sort_values(ascending=False)
        .to_frame("value")
    )
    total_val = tbl["value"].sum()
    tbl["cum_value"] = tbl["value"].cumsum()
    tbl["cum_share"] = tbl["cum_value"] / total_val
    tbl["rank"] = np.arange(1, len(tbl) + 1)
    tbl["rank_pct"] = tbl["rank"] / len(tbl)

    tbl["ABC"] = pd.cut(
        tbl["cum_share"],
        bins=[0.0, 0.80, 0.95, 1.0],
        labels=["A", "B", "C"],
        include_lowest=True,
    )
    return tbl.reset_index()


def demand_class(
    df: pd.DataFrame,
    min_days: int = 180,
) -> pd.DataFrame:
    """Classify series using Syntetos-Boylan demand categorization."""

    # Active lifespan and total units per series
    lifespan = df.groupby(SERIES, observed=True).agg(
        n_days=("Date", lambda s: (s.max() - s.min()).days + 1),
        total_units=("Units_Sold", "sum"),
    )

    valid_series = lifespan[lifespan["n_days"] >= min_days].copy()

    # Non-zero sales statistics
    nz = df[df["Units_Sold"] > 0]

    nz_stats = (
        nz.groupby(SERIES, observed=True)["Units_Sold"]
        .agg(
            n_nz="count",
            mean_nz="mean",
            std_nz=lambda s: s.std(ddof=0) if len(s) > 1 else 0.0,
        )
    )

    tbl = valid_series.join(nz_stats, how="left").fillna(
        {"n_nz": 0, "mean_nz": 0.0, "std_nz": 0.0}
    )

    tbl["zero_rate"] = 1.0 - (tbl["n_nz"] / tbl["n_days"])

    tbl["ADI"] = np.where(
        tbl["n_nz"] > 0,
        tbl["n_days"] / tbl["n_nz"],
        np.inf,
    )

    tbl["CV2"] = np.where(
        tbl["mean_nz"] > 0,
        (tbl["std_nz"] / tbl["mean_nz"]) ** 2,
        np.inf,
    )

    # Standard Syntetos-Boylan cutoffs
    conditions = [
        (tbl["ADI"] < 1.32) & (tbl["CV2"] < 0.49),
        (tbl["ADI"] < 1.32) & (tbl["CV2"] >= 0.49),
        (tbl["ADI"] >= 1.32) & (tbl["CV2"] < 0.49),
    ]

    tbl["Demand_Class"] = np.select(
        conditions,
        ["Smooth", "Erratic", "Intermittent"],
        default="Lumpy",
    )

    return tbl.reset_index()


def compute_abc_xyz(df: pd.DataFrame) -> pd.DataFrame:
    """Compute combined 9-cell ABC-XYZ portfolio matrix (Volume Value vs. Forecast Predictability)."""
    # 1. ABC Classification based on total Revenue
    abc_df = pareto(df, by="Product_ID", value="Revenue")[["Product_ID", "ABC", "value"]].rename(
        columns={"value": "Total_Revenue"}
    )

    # 2. XYZ Classification based on weekly demand coefficient of variation
    wk = (
        df.groupby(["Product_ID", pd.Grouper(key="Date", freq="W")], observed=True)["Units_Sold"]
        .sum()
        .reset_index()
    )
    cv_stats = (
        wk.groupby("Product_ID", observed=True)["Units_Sold"]
        .agg(
            weekly_mean="mean",
            weekly_std="std",
        )
    )
    cv_stats["CV_Weekly"] = np.where(
        cv_stats["weekly_mean"] > 0,
        cv_stats["weekly_std"] / cv_stats["weekly_mean"],
        np.inf,
    )

    # Cutoffs: X: CV < 0.5, Y: 0.5 <= CV <= 1.0, Z: CV > 1.0
    cv_stats["XYZ"] = pd.cut(
        cv_stats["CV_Weekly"],
        bins=[-np.inf, 0.50, 1.0, np.inf],
        labels=["X", "Y", "Z"],
    )

    merged = abc_df.merge(cv_stats.reset_index(), on="Product_ID")
    merged["Segment"] = merged["ABC"].astype(str) + merged["XYZ"].astype(str)
    return merged


def event_window(
    df: pd.DataFrame,
    event_dates: pd.Series,
    pre: int = 14,
    post: int = 14,
) -> pd.DataFrame:
    """Calculate normalized daily sales index surrounding designated event dates."""
    # Weekday-adjusted sales baseline to avoid day-of-week confounding
    base = df.groupby(SERIES + ["dow"], observed=True)["Units_Sold"].transform("mean")
    d = df.assign(_base=base).groupby("Date")[["Units_Sold", "_base"]].sum()
    d["idx"] = d["Units_Sold"] / d["_base"].replace(0, np.nan)

    rows = []
    clean_events = pd.to_datetime(event_dates).dropna().unique()
    for ev in clean_events:
        for k in range(-pre, post + 1):
            day = ev + pd.Timedelta(days=k)
            if day in d.index:
                rows.append({"Event_Date": ev, "rel_day": k, "idx": d.loc[day, "idx"]})

    if not rows:
        return pd.DataFrame(columns=["Event_Date", "rel_day", "idx"])
    return pd.DataFrame(rows)


def seasonal_naive(
    df: pd.DataFrame,
    test_days: int = 60,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Compute benchmark seasonal-naive forecast (same day last week) on final held-out window."""
    dmax = df["Date"].max()
    cutoff = dmax - pd.Timedelta(days=test_days)

    test = df[df["Date"] > cutoff][KEY + ["Category", "Units_Sold", "Price", "Revenue"]].copy()
    h = (test["Date"] - cutoff).dt.days
    # Source date is same weekday in final week of training period
    test["src_date"] = test["Date"] - pd.to_timedelta(np.ceil(h / 7).astype(int) * 7, unit="D")

    hist = df[KEY + ["Units_Sold"]].rename(columns={"Date": "src_date", "Units_Sold": "pred"})
    merged = test.merge(hist, on=["src_date", "Store_ID", "Product_ID"], how="left").fillna({"pred": 0})

    y_true = merged["Units_Sold"].to_numpy(dtype=float)
    y_pred = merged["pred"].to_numpy(dtype=float)

    sum_true = float(np.sum(y_true))
    abs_err = np.abs(y_true - y_pred)
    sq_err = (y_true - y_pred) ** 2

    wmape = float(np.sum(abs_err) / sum_true) if sum_true > 0 else 0.0
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(sq_err)))
    bias = float(np.sum(y_pred - y_true) / sum_true) if sum_true > 0 else 0.0

    metrics = {
        "WMAPE": round(wmape, 4),
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "Bias": round(bias, 4),
        "test_observations": len(merged),
        "test_days": test_days,
        "cutoff_date": cutoff.strftime("%Y-%m-%d"),
    }
    return merged, metrics


def trailing_mean_baseline(
    df: pd.DataFrame,
    window: int = 28,
    test_days: int = 60,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Compute trailing-window mean baseline on the same held-out window as seasonal_naive.

    For each Store×Product series the prediction for every test day is the
    mean of the ``window`` training days immediately preceding the cutoff.
    Only pre-cutoff rows are used; there is no look-ahead into the test period.

    Parameters
    ----------
    df:
        Full cleaned analysis-view dataset (all rows, training + test combined).
    window:
        Number of trailing pre-cutoff days used to compute the per-series mean.
        Default is 28 days.
    test_days:
        Length of the held-out evaluation horizon.  Must match the value used
        for ``seasonal_naive`` so the two baselines are comparable.

    Returns
    -------
    test_df:
        Test-period rows with an added ``pred`` column (trailing mean prediction).
    metrics:
        Dict containing WMAPE, MAE, RMSE, Bias, test_observations, test_days,
        cutoff_date, and window.
    """
    dmax = df["Date"].max()
    cutoff = dmax - pd.Timedelta(days=test_days)

    # Training window: ``window`` days ending on (and including) cutoff
    window_start = cutoff - pd.Timedelta(days=window - 1)
    train_window = df[(df["Date"] >= window_start) & (df["Date"] <= cutoff)]

    # Per-series trailing mean — strictly pre-cutoff
    series_mean = (
        train_window.groupby(SERIES, observed=True)["Units_Sold"]
        .mean()
        .rename("pred")
        .reset_index()
    )

    test = df[df["Date"] > cutoff][KEY + ["Category", "Units_Sold", "Price", "Revenue"]].copy()
    merged = test.merge(series_mean, on=SERIES, how="left").fillna({"pred": 0.0})

    y_true = merged["Units_Sold"].to_numpy(dtype=float)
    y_pred = merged["pred"].to_numpy(dtype=float)

    sum_true = float(np.sum(y_true))
    abs_err = np.abs(y_true - y_pred)
    sq_err = (y_true - y_pred) ** 2

    wmape = float(np.sum(abs_err) / sum_true) if sum_true > 0 else 0.0
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(sq_err)))
    bias = float(np.sum(y_pred - y_true) / sum_true) if sum_true > 0 else 0.0

    metrics: Dict[str, float] = {
        "WMAPE": round(wmape, 4),
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "Bias": round(bias, 4),
        "test_observations": len(merged),
        "test_days": test_days,
        "cutoff_date": cutoff.strftime("%Y-%m-%d"),
        "window": window,
    }
    return merged, metrics


def decompose_revenue(
    df: pd.DataFrame,
    freq: str = "MS",
    by: Optional[str] = None,
    trim_incomplete: bool = True,
) -> pd.DataFrame:
    """Decompose period-over-period revenue change into price, volume, and interaction effects.

    Uses the standard multiplicative decomposition:

        ΔRevenue  =  Volume_effect + Price_effect + Interaction_effect

    where, for two consecutive periods (base → current):

        Volume_effect      = ΔQ  × P_base
        Price_effect       = ΔP  × Q_base (captures both pure price adjustments and product-mix changes)
        Interaction_effect = ΔQ  × ΔP
        Reconciliation     = Volume_effect + Price_effect + Interaction_effect == ΔRevenue

    Note on Aggregate Price Effect:
        In aggregate basket calculations, average price is volume-weighted:
        P = (∑ p_i · q_i) / (∑ q_i). Therefore, ΔP reflects both individual
        SKU shelf-price changes and product-mix shifts (consumer substitution
        between higher- and lower-priced products/categories).

    Parameters
    ----------
    df:
        Analysis-view dataset with ``Date``, ``Units_Sold``, ``Price``, and/or ``Revenue`` columns.
    freq:
        Pandas offset alias for the aggregation period (default ``"MS"`` = month-start).
    by:
        Optional grouping column (e.g. ``"Category"``).  When supplied the
        decomposition is performed independently per group.
    trim_incomplete:
        Whether to exclude incomplete boundary periods (e.g. initial and terminal
        partial months) before computing period-over-period comparisons. Default True.

    Returns
    -------
    DataFrame with columns: Date, [by,] revenue, units, avg_price,
        revenue_prev, units_prev, price_prev,
        delta_revenue, delta_units, delta_price,
        volume_effect, price_effect, interaction_effect,
        reconciliation_error (should be ~0.0).
    """
    # 1. Use float64 arithmetic for revenue and units without modifying input df
    u_f64 = df["Units_Sold"].astype(np.float64) if "Units_Sold" in df.columns else None
    p_f64 = df["Price"].astype(np.float64) if "Price" in df.columns else None

    if u_f64 is not None and p_f64 is not None:
        rev_f64 = u_f64 * p_f64
    elif "Revenue" in df.columns:
        rev_f64 = df["Revenue"].astype(np.float64)
    else:
        raise ValueError("Dataset must contain either 'Revenue' or both 'Units_Sold' and 'Price'.")

    df_work = pd.DataFrame({
        "Date": df["Date"],
        "revenue": rev_f64,
        "units": u_f64 if u_f64 is not None else np.ones(len(df), dtype=np.float64),
    })
    if by and by in df.columns:
        df_work[by] = df[by]

    keys: List[Union[pd.Grouper, str]] = [pd.Grouper(key="Date", freq=freq)]
    if by:
        keys.append(by)

    agg = (
        df_work.groupby(keys, observed=True)
        .agg(revenue=("revenue", "sum"), units=("units", "sum"))
        .reset_index()
        .sort_values(["Date"] if not by else ["Date", by])
    )

    # Exclude incomplete boundary periods (e.g. initial and terminal partial calendar months)
    if trim_incomplete and freq.upper() in ("MS", "M", "W", "W-SUN"):
        unique_dates = sorted(agg["Date"].unique())
        if len(unique_dates) > 2:
            boundary_dates = {unique_dates[0], unique_dates[-1]}
            agg = agg[~agg["Date"].isin(boundary_dates)].reset_index(drop=True)

    # Use volume-weighted implied price (revenue / units) so the identity
    # Revenue = Price * Units holds exactly in float64 precision:
    # ΔRevenue = ΔQ·P_prev + ΔP·Q_prev + ΔQ·ΔP
    agg["avg_price"] = np.where(agg["units"] > 0, agg["revenue"] / agg["units"], 0.0)

    group_cols: List[str] = [by] if by else []

    if group_cols:
        agg = agg.sort_values(group_cols + ["Date"])
        agg["revenue_prev"] = agg.groupby(group_cols, observed=True)["revenue"].shift(1)
        agg["units_prev"] = agg.groupby(group_cols, observed=True)["units"].shift(1)
        agg["price_prev"] = agg.groupby(group_cols, observed=True)["avg_price"].shift(1)
    else:
        agg = agg.sort_values("Date")
        agg["revenue_prev"] = agg["revenue"].shift(1)
        agg["units_prev"] = agg["units"].shift(1)
        agg["price_prev"] = agg["avg_price"].shift(1)

    # Drop first period per group (no prior complete period to compare against)
    agg = agg.dropna(subset=["revenue_prev"]).reset_index(drop=True)

    agg["delta_revenue"] = agg["revenue"] - agg["revenue_prev"]
    agg["delta_units"] = agg["units"] - agg["units_prev"]
    agg["delta_price"] = agg["avg_price"] - agg["price_prev"]

    # Multiplicative decomposition
    agg["volume_effect"] = agg["delta_units"] * agg["price_prev"]
    agg["price_effect"] = agg["delta_price"] * agg["units_prev"]
    agg["interaction_effect"] = agg["delta_units"] * agg["delta_price"]

    # Reconciliation check: sum of effects must equal delta_revenue
    agg["reconciliation_error"] = (
        agg["volume_effect"] + agg["price_effect"] + agg["interaction_effect"]
        - agg["delta_revenue"]
    ).abs()

    return agg
