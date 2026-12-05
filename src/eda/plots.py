"""High-resolution visualization generators for retail exploratory data analysis."""
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf

from src.eda.aggregate import agg_by, compute_abc_xyz, demand_class, event_window, pareto
from src.eda.style import PALETTE, save_fig


def plot_daily_sales_trend(df: pd.DataFrame, name: str = "daily_sales_trend") -> go.Figure:
    """Plot aggregate daily units demanded and revenue with 7d and 28d rolling averages."""
    daily = agg_by(df, freq="D", trim_incomplete=False)
    daily["units_7d"] = daily["units"].rolling(7, center=True).mean()
    daily["units_28d"] = daily["units"].rolling(28, center=True).mean()

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
        subplot_titles=("Total Daily Units Demanded (with 7d & 28d Moving Averages)", "Total Daily Projected Revenue (₹)")
    )

    # Units panel
    fig.add_trace(
        go.Scatter(x=daily["Date"], y=daily["units"], name="Daily Units", line=dict(color="#BDC3C7", width=1), opacity=0.7),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=daily["Date"], y=daily["units_7d"], name="7-Day MA", line=dict(color="#E67E22", width=2)),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=daily["Date"], y=daily["units_28d"], name="28-Day MA", line=dict(color="#2980B9", width=2.5)),
        row=1, col=1
    )

    # Revenue panel
    daily["rev_28d"] = daily["revenue"].rolling(28, center=True).mean()
    fig.add_trace(
        go.Scatter(x=daily["Date"], y=daily["revenue"], name="Daily Revenue", line=dict(color="#95A5A6", width=1), opacity=0.6),
        row=2, col=1
    )
    fig.add_trace(
        go.Scatter(x=daily["Date"], y=daily["rev_28d"], name="28-Day MA Revenue", line=dict(color="#27AE60", width=2)),
        row=2, col=1
    )

    fig.update_layout(height=650, title="Multi-Year Macro Retail Demand & Revenue Trajectory (2011–2016)")
    fig.update_yaxes(title_text="Units Sold", row=1, col=1)
    fig.update_yaxes(title_text="Revenue (₹)", row=2, col=1)
    save_fig(fig, name, height=650)
    return fig


def plot_weekly_by_category(df: pd.DataFrame, name: str = "weekly_category_trend") -> go.Figure:
    """Plot weekly aggregate demand trajectory across merchandise categories."""
    weekly = agg_by(df, freq="W-SUN", by="Category", trim_incomplete=True)
    fig = px.line(
        weekly, x="Date", y="units", color="Category",
        color_discrete_sequence=PALETTE,
        title="Weekly Demand Trajectory by Super-Category",
        labels={"units": "Total Units Demanded", "Date": "Calendar Week"}
    )
    fig.update_layout(height=480)
    save_fig(fig, name)
    return fig


def plot_monthly_growth(df: pd.DataFrame, name: str = "monthly_growth") -> go.Figure:
    """Plot monthly total revenue and Year-over-Year (YoY) revenue growth rates."""
    monthly = agg_by(df, freq="MS", trim_incomplete=True)
    monthly["Year"] = monthly["Date"].dt.year
    monthly["Month"] = monthly["Date"].dt.month

    # Calculate YoY Growth
    monthly["rev_yoy"] = monthly.groupby("Month")["revenue"].pct_change(periods=1) * 100

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(x=monthly["Date"], y=monthly["revenue"], name="Monthly Revenue (₹)", marker_color="#3498DB", opacity=0.85),
        secondary_y=False
    )
    fig.add_trace(
        go.Scatter(x=monthly["Date"], y=monthly["rev_yoy"], name="YoY Growth (%)", line=dict(color="#E74C3C", width=2), mode="lines+markers"),
        secondary_y=True
    )

    fig.update_layout(title="Monthly Retail Sales & Year-over-Year Revenue Growth", height=500)
    fig.update_yaxes(title_text="Total Revenue (₹)", secondary_y=False)
    fig.update_yaxes(title_text="YoY Growth Rate (%)", secondary_y=True)
    save_fig(fig, name)
    return fig


def plot_product_pareto(df: pd.DataFrame, name: str = "product_pareto") -> go.Figure:
    """Plot cumulative revenue Pareto curve (80/20 rule) across SKUs."""
    p_df = pareto(df, by="Product_ID", value="Revenue")
    n_a = (p_df["ABC"] == "A").sum()
    n_total = len(p_df)
    pct_a = (n_a / n_total) * 100

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=p_df["rank_pct"] * 100, y=p_df["cum_share"] * 100,
        mode="lines", name="Revenue Concentration", line=dict(color="#2980B9", width=3)
    ))
    # Reference thresholds
    fig.add_hline(y=80, line_dash="dash", line_color="#E74C3C", annotation_text="80% Revenue (Class A)")
    fig.add_hline(y=95, line_dash="dash", line_color="#F39C12", annotation_text="95% Revenue (Class B)")
    fig.add_vline(x=pct_a, line_dash="dot", line_color="#27AE60", annotation_text=f"{pct_a:.1f}% SKUs generate 80% Rev")

    fig.update_layout(
        title="Merchandise Revenue Pareto Distribution (ABC Analysis)",
        xaxis_title="Cumulative Product Percentage (%)",
        yaxis_title="Cumulative Revenue Percentage (%)",
        height=500
    )
    save_fig(fig, name)
    return fig


def plot_category_share(df: pd.DataFrame, name: str = "category_shares") -> go.Figure:
    """Plot unit volume share vs revenue share across merchandise super-categories."""
    cat_summary = df.groupby("Category", observed=True).agg(
        Total_Units=("Units_Sold", "sum"),
        Total_Revenue=("Revenue", "sum")
    ).reset_index()

    fig = make_subplots(rows=1, cols=2, specs=[[{"type": "domain"}, {"type": "domain"}]],
                        subplot_titles=("Unit Demand Share", "Revenue Share"))
    fig.add_trace(go.Pie(labels=cat_summary["Category"], values=cat_summary["Total_Units"], name="Units", marker_colors=PALETTE[:3]), 1, 1)
    fig.add_trace(go.Pie(labels=cat_summary["Category"], values=cat_summary["Total_Revenue"], name="Revenue", marker_colors=PALETTE[:3]), 1, 2)
    fig.update_layout(title="Merchandise Portfolio Contribution: Volume vs Value Share", height=450)
    save_fig(fig, name)
    return fig


def plot_store_rankings(df: pd.DataFrame, store_master: pd.DataFrame, name: str = "store_ranking") -> go.Figure:
    """Plot store revenue ranking annotated with operational format and city."""
    sm_sub = store_master[["Store_ID", "City", "Store_Type", "Size_Sqft"]].drop_duplicates()
    s_agg = df.groupby("Store_ID", observed=True).agg(
        Total_Revenue=("Revenue", "sum"),
        Total_Units=("Units_Sold", "sum")
    ).reset_index().merge(sm_sub, on="Store_ID")
    s_agg = s_agg.sort_values("Total_Revenue", ascending=True)

    fig = px.bar(
        s_agg, x="Total_Revenue", y="Store_ID", color="Store_Type",
        hover_data=["City", "Size_Sqft", "Total_Units"],
        orientation="h",
        title="Store Revenue Performance Hierarchy by Retail Format",
        labels={"Total_Revenue": "Total Revenue (₹)", "Store_ID": "Retail Store"}
    )
    fig.update_layout(height=520)
    save_fig(fig, name)
    return fig


def plot_seasonality_profiles(df: pd.DataFrame, name: str = "seasonality_profiles") -> go.Figure:
    """Plot day-of-week and month-of-year normalized demand index profiles by category."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Day-of-Week Seasonality Index", "Month-of-Year Seasonality Index"))

    # Day of week index
    dow_agg = df.groupby(["Category", "dow"], observed=True)["Units_Sold"].mean().unstack("dow")
    dow_norm = dow_agg.div(dow_agg.mean(axis=1), axis=0)
    day_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    for i, cat in enumerate(dow_norm.index):
        fig.add_trace(
            go.Scatter(x=day_labels, y=dow_norm.loc[cat], mode="lines+markers", name=cat, line=dict(color=PALETTE[i % len(PALETTE)])),
            row=1, col=1
        )

    # Month of year index
    m_agg = df.groupby(["Category", "Month"], observed=True)["Units_Sold"].mean().unstack("Month")
    m_norm = m_agg.div(m_agg.mean(axis=1), axis=0)
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    for i, cat in enumerate(m_norm.index):
        fig.add_trace(
            go.Scatter(x=month_labels, y=m_norm.loc[cat], mode="lines+markers", name=cat, showlegend=False, line=dict(color=PALETTE[i % len(PALETTE)])),
            row=1, col=2
        )

    fig.update_layout(title="Temporal Seasonality Dynamics (Baseline = 1.0)", height=480)
    fig.update_yaxes(title_text="Normalized Demand Ratio", row=1, col=1)
    fig.update_yaxes(title_text="Normalized Demand Ratio", row=1, col=2)
    save_fig(fig, name)
    return fig


def plot_stl_decomposition(df: pd.DataFrame, name: str = "stl_decomposition") -> go.Figure:
    """Plot STL time series decomposition (Trend, Weekly Seasonality, Residual)."""
    daily = df.groupby("Date", observed=True)["Units_Sold"].sum().asfreq("D", fill_value=0)
    res = STL(daily, period=7, robust=True).fit()

    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=("Observed Total Demand", "Underlying Trend", "Weekly Seasonal Cycle", "Residual Irregular Variations"))

    fig.add_trace(go.Scatter(x=daily.index, y=daily.values, name="Observed", line=dict(color="#7F8C8D", width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=daily.index, y=res.trend, name="Trend", line=dict(color="#2980B9", width=2)), row=2, col=1)
    fig.add_trace(go.Scatter(x=daily.index, y=res.seasonal, name="Seasonal (7d)", line=dict(color="#E67E22", width=1.5)), row=3, col=1)
    fig.add_trace(go.Scatter(x=daily.index, y=res.resid, name="Residual", line=dict(color="#95A5A6", width=1), mode="markers", marker=dict(size=3)), row=4, col=1)

    fig.update_layout(title="STL Decomposition Analysis of Total Retail Demand", height=750, showlegend=False)
    save_fig(fig, name, height=750)
    return fig


def plot_acf_pacf(df: pd.DataFrame, name: str = "acf_pacf_lags") -> go.Figure:
    """Plot average Autocorrelation Function (ACF) across representative series highlighting key lags."""
    rng = np.random.default_rng(42)
    series_keys = df[["Store_ID", "Product_ID"]].drop_duplicates().sample(250, random_state=42).itertuples(index=False)

    acf_list = []
    nlags = 35
    for row in series_keys:
        s_id, p_id = row.Store_ID, row.Product_ID
        sub = df[(df["Store_ID"] == s_id) & (df["Product_ID"] == p_id)]["Units_Sold"].to_numpy(dtype=float)
        if len(sub) > nlags * 2 and sub.std() > 0:
            acf_list.append(acf(sub, nlags=nlags, fft=True))

    mean_acf = np.nanmean(acf_list, axis=0)
    lags = np.arange(len(mean_acf))

    fig = go.Figure()
    fig.add_trace(go.Bar(x=lags, y=mean_acf, name="Mean Autocorrelation", marker_color="#34495E"))

    # Highlight planned feature lags: 1, 7, 14, 21, 28
    for lag in [1, 7, 14, 21, 28]:
        fig.add_trace(go.Bar(
            x=[lag], y=[mean_acf[lag]], name=f"Lag {lag}",
            marker_color="#E74C3C", showlegend=(lag == 7)
        ))

    fig.update_layout(
        title="Average Autocorrelation Function (ACF) Across Sampled Series (Key Lags Highlighted)",
        xaxis_title="Temporal Lag (Days)",
        yaxis_title="Autocorrelation Coefficient",
        height=480
    )
    save_fig(fig, name)
    return fig


def plot_promo_lift_by_depth(df: pd.DataFrame, name: str = "promo_lift_by_depth") -> go.Figure:
    """Plot empirical promotional lift across discount depth buckets."""
    # Weekday-adjusted units sold
    df_calc = df.copy()
    dow_mean = df_calc.groupby(["Store_ID", "Product_ID", "dow"], observed=True)["Units_Sold"].transform("mean")
    df_calc["adj_units"] = df_calc["Units_Sold"] / dow_mean.replace(0, np.nan)

    # Filter promoted days
    promo_days = df_calc[df_calc["Promotion"] == 1].copy()
    promo_days["Discount_Bucket"] = pd.cut(
        promo_days["Discount_Pct"],
        bins=[0.05, 0.10, 0.20, 0.30, 1.0],
        labels=["5%–10%", "10%–20%", "20%–30%", ">30%"],
        include_lowest=True
    )

    lift_stats = promo_days.groupby(["Category", "Discount_Bucket"], observed=True)["adj_units"].mean().unstack("Category") - 1.0
    lift_pct = lift_stats * 100

    fig = go.Figure()
    for i, cat in enumerate(lift_pct.columns):
        fig.add_trace(go.Bar(
            x=lift_pct.index, y=lift_pct[cat], name=cat, marker_color=PALETTE[i % len(PALETTE)]
        ))

    fig.update_layout(
        barmode="group",
        title="Promotional Demand Lift by Discount Depth Tier",
        xaxis_title="Discount Depth Tier (% Below Regular Shelf Price)",
        yaxis_title="Mean Demand Lift (%) vs Baseline",
        height=500
    )
    save_fig(fig, name)
    return fig


def plot_price_elasticity(df: pd.DataFrame, name: str = "price_elasticity") -> go.Figure:
    """Plot relative shelf price vs normalized consumer demand response."""
    df_sub = df[(df["Units_Sold"] > 0) & (df["Regular_Price"] > 0)].copy()
    df_sub["rel_price"] = (df_sub["Price"] / df_sub["Regular_Price"]).round(2)
    # Filter reasonable bounds
    df_sub = df_sub[(df_sub["rel_price"] >= 0.70) & (df_sub["rel_price"] <= 1.15)]

    elasticity_curve = df_sub.groupby(["Category", "rel_price"], observed=True)["Units_Sold"].mean().reset_index()

    fig = px.line(
        elasticity_curve, x="rel_price", y="Units_Sold", color="Category",
        color_discrete_sequence=PALETTE,
        title="Empirical Price Elasticity: Relative Price (Price / Regular_Price) vs Demand",
        labels={"rel_price": "Relative Shelf Price Ratio", "Units_Sold": "Mean Units Demanded"}
    )
    fig.add_vline(x=1.0, line_dash="dash", line_color="#7F8C8D", annotation_text="Standard Regular Price")
    fig.update_layout(height=480)
    save_fig(fig, name)
    return fig


def plot_event_window(df: pd.DataFrame, cal_df: pd.DataFrame, name: str = "festival_event_window") -> go.Figure:
    """Plot relative sales index during ±14-day window around major festival dates."""
    diwali_dates = cal_df.loc[cal_df["Holiday_Name"].str.contains("Diwali", na=False), "Date"]
    ev_df = event_window(df, diwali_dates, pre=14, post=14)
    profile = ev_df.groupby("rel_day")["idx"].agg(["mean", "std"]).reset_index()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=profile["rel_day"], y=profile["mean"],
        mode="lines+markers", name="Normalized Demand Index",
        line=dict(color="#E67E22", width=3)
    ))
    # Fill standard deviation bounds
    fig.add_trace(go.Scatter(
        x=np.concatenate([profile["rel_day"], profile["rel_day"][::-1]]),
        y=np.concatenate([profile["mean"] + profile["std"], (profile["mean"] - profile["std"])[::-1]]),
        fill="toself", fillcolor="rgba(230, 126, 34, 0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        name="±1 Standard Deviation"
    ))
    fig.add_vline(x=0, line_dash="dash", line_color="#C0392B", annotation_text="Festival Peak (Day 0)")
    fig.add_vrect(x0=-7, x1=0, fillcolor="rgba(46, 204, 113, 0.15)", line_width=0, annotation_text="7-Day Pre-Festival Window")

    fig.update_layout(
        title="Festival Demand Surge Profile (±14 Days Around Major Festivals)",
        xaxis_title="Days Relative to Festival (0 = Festival Day)",
        yaxis_title="Demand Index Ratio (Baseline = 1.0)",
        height=500
    )
    save_fig(fig, name)
    return fig


def plot_demand_quadrants(demand_df: pd.DataFrame, name: str = "demand_quadrants_adi_cv2") -> go.Figure:
    """Plot Syntetos-Boylan demand categorization scatter (ADI vs CV^2)."""
    fig = px.scatter(
        demand_df, x="ADI", y="CV2", color="Demand_Class",
        color_discrete_map={"Smooth": "#2ECC71", "Erratic": "#F39C12", "Intermittent": "#3498DB", "Lumpy": "#E74C3C"},
        hover_data=["Store_ID", "Product_ID", "zero_rate", "total_units"],
        title="Syntetos-Boylan Demand Quadrant Classification (Intermittency vs Volatility)",
        labels={"ADI": "Average Demand Interval (ADI)", "CV2": "Squared Coeff of Variation (CV²)"}
    )
    # Threshold cutoffs
    fig.add_vline(x=1.32, line_dash="dash", line_color="#7F8C8D")
    fig.add_hline(y=0.49, line_dash="dash", line_color="#7F8C8D")
    fig.update_xaxes(range=[1.0, 5.0])
    fig.update_yaxes(range=[0.0, 4.0])
    fig.update_layout(height=520)
    save_fig(fig, name)
    return fig


def plot_abc_xyz_matrix(abc_xyz_df: pd.DataFrame, name: str = "abc_xyz_matrix") -> go.Figure:
    """Plot 9-cell ABC-XYZ portfolio matrix heatmap."""
    matrix_counts = pd.crosstab(abc_xyz_df["ABC"], abc_xyz_df["XYZ"], normalize=False)
    # Reindex explicitly
    matrix_counts = matrix_counts.reindex(index=["A", "B", "C"], columns=["X", "Y", "Z"]).fillna(0)

    fig = go.Figure(data=go.Heatmap(
        z=matrix_counts.values,
        x=["X (High Predictability)", "Y (Medium)", "Z (Low Predictability)"],
        y=["A (Top 80% Rev)", "B (Next 15%)", "C (Bottom 5%)"],
        colorscale="Blues", text=matrix_counts.values, texttemplate="%{text} SKUs",
        hoverongaps=False
    ))
    fig.update_layout(title="Merchandise ABC-XYZ Portfolio Matrix (Revenue vs Predictability)", height=450)
    save_fig(fig, name)
    return fig


def plot_weather_inventory(df: pd.DataFrame, name: str = "weather_inventory_correlation") -> go.Figure:
    """Plot temperature correlation and stockout incident rates across merchandise categories."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Mean Daily Demand by Temperature Decile", "Stockout Incident Rate by Category"))

    # Temperature deciles vs demand
    df_w = df.copy()
    df_w["Temp_Decile"] = pd.qcut(df_w["Temperature"], q=8, duplicates="drop")
    t_curve = df_w.groupby(["Category", "Temp_Decile"], observed=True)["Units_Sold"].mean().unstack("Category")

    x_labels = [f"{interval.left:.0f}–{interval.right:.0f}°C" for interval in t_curve.index]
    for i, cat in enumerate(t_curve.columns):
        fig.add_trace(go.Scatter(x=x_labels, y=t_curve[cat], name=cat, mode="lines+markers", line=dict(color=PALETTE[i % len(PALETTE)])), 1, 1)

    # Stockout rate by category
    so_cat = (df.groupby("Category", observed=True)["Stockout_Flag"].mean() * 100).reset_index()
    fig.add_trace(go.Bar(x=so_cat["Category"], y=so_cat["Stockout_Flag"], name="Stockout %", marker_color="#E74C3C", showlegend=False), 1, 2)

    fig.update_layout(title="External Environmental & Inventory Operational Influences", height=480)
    fig.update_yaxes(title_text="Mean Units Demanded", row=1, col=1)
    fig.update_yaxes(title_text="Stockout Days (%)", row=1, col=2)
    save_fig(fig, name)
    return fig


def plot_seasonal_naive_benchmark(test_df: pd.DataFrame, name: str = "seasonal_naive_benchmark") -> go.Figure:
    """Plot actual vs seasonal-naive benchmark predictions over the 60-day test evaluation window."""
    daily_test = test_df.groupby("Date", observed=True)[["Units_Sold", "pred"]].sum().reset_index()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily_test["Date"], y=daily_test["Units_Sold"], name="Actual Observed Sales", line=dict(color="#2980B9", width=2)))
    fig.add_trace(go.Scatter(x=daily_test["Date"], y=daily_test["pred"], name="Seasonal Naive Benchmark", line=dict(color="#E67E22", width=1.5, dash="dash")))

    fig.update_layout(
        title="Held-out 60-Day Evaluation Window: Actual Demand vs Seasonal-Naive Baseline",
        xaxis_title="Date",
        yaxis_title="Total Daily Units Demanded",
        height=480
    )
    save_fig(fig, name)
    return fig


def plot_baseline_comparison(
    sn_test_df: pd.DataFrame,
    tm_test_df: pd.DataFrame,
    sn_metrics: dict,
    tm_metrics: dict,
    name: str = "baseline_comparison",
) -> go.Figure:
    """Plot actual demand vs both baselines and a side-by-side metrics bar chart.

    Parameters
    ----------
    sn_test_df:
        Output of ``seasonal_naive()`` — test-period rows with ``pred`` column.
    tm_test_df:
        Output of ``trailing_mean_baseline()`` — same period with ``pred`` column.
    sn_metrics:
        Metrics dict from ``seasonal_naive()``.
    tm_metrics:
        Metrics dict from ``trailing_mean_baseline()``.
    name:
        Output filename stem (no extension).
    """
    sn_daily = sn_test_df.groupby("Date", observed=True)[["Units_Sold", "pred"]].sum().reset_index()
    tm_daily = tm_test_df.groupby("Date", observed=True)[["Units_Sold", "pred"]].sum().reset_index()

    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=(
            "60-Day Evaluation Window: Actual vs Both Baselines",
            "Baseline Comparison — Key Metrics",
        ),
        vertical_spacing=0.14,
        row_heights=[0.6, 0.4],
    )

    # Time-series panel
    fig.add_trace(
        go.Scatter(x=sn_daily["Date"], y=sn_daily["Units_Sold"], name="Actual", line=dict(color="#2980B9", width=2)),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=sn_daily["Date"], y=sn_daily["pred"], name="Seasonal Naive", line=dict(color="#E67E22", width=1.5, dash="dash")),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=tm_daily["Date"], y=tm_daily["pred"], name=f"Trailing {tm_metrics['window']}d Mean", line=dict(color="#2ECC71", width=1.5, dash="dot")),
        row=1, col=1,
    )

    # Metrics bar chart
    metric_labels = ["WMAPE (%)", "MAE (units)", "RMSE (units)", "Bias (%)"]
    sn_vals = [
        round(sn_metrics["WMAPE"] * 100, 2),
        round(sn_metrics["MAE"], 4),
        round(sn_metrics["RMSE"], 4),
        round(sn_metrics["Bias"] * 100, 2),
    ]
    tm_vals = [
        round(tm_metrics["WMAPE"] * 100, 2),
        round(tm_metrics["MAE"], 4),
        round(tm_metrics["RMSE"], 4),
        round(tm_metrics["Bias"] * 100, 2),
    ]
    fig.add_trace(
        go.Bar(x=metric_labels, y=sn_vals, name="Seasonal Naive", marker_color="#E67E22", text=[str(v) for v in sn_vals], textposition="outside"),
        row=2, col=1,
    )
    fig.add_trace(
        go.Bar(x=metric_labels, y=tm_vals, name=f"Trailing {tm_metrics['window']}d Mean", marker_color="#2ECC71", text=[str(v) for v in tm_vals], textposition="outside"),
        row=2, col=1,
    )

    fig.update_layout(
        height=750,
        barmode="group",
        title="Baseline Comparison: Seasonal Naive vs Trailing 28-Day Mean",
    )
    fig.update_yaxes(title_text="Total Daily Units", row=1, col=1)
    fig.update_yaxes(title_text="Metric Value", row=2, col=1)
    save_fig(fig, name)
    return fig


def plot_revenue_decomposition(
    decomp_df: pd.DataFrame,
    name: str = "revenue_decomposition",
) -> go.Figure:
    """Plot period-over-period revenue decomposition into price, volume, and interaction effects.

    Parameters
    ----------
    decomp_df:
        Output of ``decompose_revenue()``.
    name:
        Output filename stem.
    """
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        subplot_titles=("Monthly Revenue Change (ΔRevenue) Across Complete Months", "Decomposition: Volume / Price (incl. Product Mix) / Interaction Effects"),
        vertical_spacing=0.10,
    )

    # Delta revenue bars
    colors = ["#E74C3C" if v < 0 else "#2ECC71" for v in decomp_df["delta_revenue"]]
    fig.add_trace(
        go.Bar(x=decomp_df["Date"], y=decomp_df["delta_revenue"], marker_color=colors, name="ΔRevenue"),
        row=1, col=1,
    )

    # Stacked effect bars
    fig.add_trace(
        go.Bar(x=decomp_df["Date"], y=decomp_df["volume_effect"], name="Volume Effect", marker_color="#3498DB"),
        row=2, col=1,
    )
    fig.add_trace(
        go.Bar(x=decomp_df["Date"], y=decomp_df["price_effect"], name="Price Effect (incl. Product Mix)", marker_color="#9B59B6"),
        row=2, col=1,
    )
    fig.add_trace(
        go.Bar(x=decomp_df["Date"], y=decomp_df["interaction_effect"], name="Interaction Effect", marker_color="#F39C12"),
        row=2, col=1,
    )

    fig.update_layout(
        height=620,
        barmode="relative",
        title="Monthly Revenue Decomposition: Volume × Price (incl. Product Mix) × Interaction",
    )
    fig.update_yaxes(title_text="ΔRevenue (₹)", row=1, col=1)
    fig.update_yaxes(title_text="Effect (₹)", row=2, col=1)
    save_fig(fig, name)
    return fig
