"""Orchestrator script to execute Day 5 EDA analysis and generate all report artifacts."""
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import EXTERNAL_DIR, INTERIM_DIR, PROCESSED_DIR, ROOT
from src.eda.aggregate import (
    agg_by,
    compute_abc_xyz,
    decompose_revenue,
    demand_class,
    event_window,
    pareto,
    seasonal_naive,
    trailing_mean_baseline,
)
from src.eda.load import analysis_view, load_clean
from src.eda.plots import (
    plot_abc_xyz_matrix,
    plot_acf_pacf,
    plot_baseline_comparison,
    plot_category_share,
    plot_daily_sales_trend,
    plot_demand_quadrants,
    plot_event_window,
    plot_monthly_growth,
    plot_price_elasticity,
    plot_product_pareto,
    plot_promo_lift_by_depth,
    plot_revenue_decomposition,
    plot_seasonal_naive_benchmark,
    plot_seasonality_profiles,
    plot_stl_decomposition,
    plot_store_rankings,
    plot_weather_inventory,
    plot_weekly_by_category,
)
from src.eda.style import set_style

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    logger.info("Starting Day 5 EDA execution...")
    set_style()

    # 1. Load data
    logger.info("Loading cleaned dataset...")
    df = load_clean()
    av = analysis_view(df)
    logger.info("Loaded %d clean rows (%d analysis view rows, %.2f%% retained).", len(df), len(av), len(av) / len(df) * 100)

    sm_path = INTERIM_DIR / "store_master.parquet"
    if not sm_path.exists():
        sm_path = EXTERNAL_DIR / "store_master.parquet"
    store_master = pd.read_parquet(sm_path)

    cal_path = EXTERNAL_DIR / "holidays_india.parquet"
    cal_df = pd.read_parquet(cal_path)

    eda_data_dir = PROCESSED_DIR / "eda"
    eda_data_dir.mkdir(parents=True, exist_ok=True)

    # 2. Generate and export figures
    logger.info("Generating Chart 1: Daily sales & revenue trend...")
    plot_daily_sales_trend(av)

    logger.info("Generating Chart 2: Weekly demand by category...")
    plot_weekly_by_category(av)

    logger.info("Generating Chart 3: Monthly revenue & YoY growth...")
    plot_monthly_growth(av)

    logger.info("Generating Chart 4: Product Pareto curve...")
    plot_product_pareto(av)

    logger.info("Generating Chart 5: Category volume & value shares...")
    plot_category_share(av)

    logger.info("Generating Chart 6: Store hierarchy ranking...")
    plot_store_rankings(av, store_master)

    logger.info("Generating Chart 7: Temporal seasonality profiles...")
    plot_seasonality_profiles(av)

    logger.info("Generating Chart 8: STL decomposition...")
    plot_stl_decomposition(av)

    logger.info("Generating Chart 9: Average series ACF across lags...")
    plot_acf_pacf(av)

    logger.info("Generating Chart 10: Promotional lift by discount depth...")
    plot_promo_lift_by_depth(av)

    logger.info("Generating Chart 11: Price elasticity curve...")
    plot_price_elasticity(av)

    logger.info("Generating Chart 12: Festival event window surge...")
    plot_event_window(av, cal_df)

    logger.info("Generating Chart 13: Syntetos-Boylan demand quadrants...")
    demand_df = demand_class(av)
    plot_demand_quadrants(demand_df)

    logger.info("Generating Chart 14: ABC-XYZ portfolio matrix...")
    abc_xyz_df = compute_abc_xyz(av)
    plot_abc_xyz_matrix(abc_xyz_df)

    logger.info("Generating Chart 15: Weather and inventory correlation...")
    plot_weather_inventory(av)

    logger.info("Generating Chart 16: Seasonal-naive benchmark test evaluation...")
    test_df, metrics = seasonal_naive(av, test_days=60)
    plot_seasonal_naive_benchmark(test_df)

    logger.info("Generating Chart 17: Trailing 28-day mean baseline...")
    tm_test_df, tm_metrics = trailing_mean_baseline(av, window=28, test_days=60)

    logger.info("Generating Chart 18: Baseline comparison (seasonal naive vs trailing mean)...")
    plot_baseline_comparison(test_df, tm_test_df, metrics, tm_metrics)

    logger.info("Generating Chart 19: Revenue decomposition (price / volume / interaction)...")
    rev_decomp = decompose_revenue(av, freq="MS")
    plot_revenue_decomposition(rev_decomp)

    # 3. Save summary tables for dashboard consumption
    logger.info("Saving summary tables to %s...", eda_data_dir)
    daily_tbl = agg_by(av, freq="D", trim_incomplete=False)
    daily_tbl.to_parquet(eda_data_dir / "daily_totals.parquet", index=False)

    weekly_cat = agg_by(av, freq="W-SUN", by="Category", trim_incomplete=True)
    weekly_cat.to_parquet(eda_data_dir / "weekly_by_category.parquet", index=False)

    monthly_store = agg_by(av, freq="MS", by="Store_ID", trim_incomplete=True)
    monthly_store.to_parquet(eda_data_dir / "monthly_by_store.parquet", index=False)

    # Product summary combining ABC, XYZ, and demand class
    prod_summary = abc_xyz_df.merge(
        demand_df.groupby("Product_ID", observed=True)[["zero_rate", "ADI", "CV2", "Demand_Class"]].first().reset_index(),
        on="Product_ID",
        how="left"
    )
    prod_summary.to_parquet(eda_data_dir / "product_summary.parquet", index=False)

    # Seasonality profiles table
    dow_norm = av.groupby(["Category", "dow"], observed=True)["Units_Sold"].mean().unstack("dow")
    dow_norm = dow_norm.div(dow_norm.mean(axis=1), axis=0).reset_index()
    dow_norm.to_parquet(eda_data_dir / "seasonality_profiles.parquet", index=False)

    # Event window table
    diwali_dates = cal_df.loc[cal_df["Holiday_Name"].str.contains("Diwali", na=False), "Date"]
    ev_df = event_window(av, diwali_dates, pre=14, post=14)
    ev_df.to_parquet(eda_data_dir / "event_windows.parquet", index=False)

    # Baseline benchmark metrics table
    b_df = pd.DataFrame([metrics])
    b_df.to_parquet(eda_data_dir / "baseline_metrics.parquet", index=False)

    # Segmented baseline evaluation
    cat_metrics = []
    for cat, c_sub in test_df.groupby("Category"):
        y_t = c_sub["Units_Sold"].to_numpy(dtype=float)
        y_p = c_sub["pred"].to_numpy(dtype=float)
        wmape_c = float(np.sum(np.abs(y_t - y_p)) / np.sum(y_t))
        cat_metrics.append({"Segment_Type": "Category", "Segment": cat, "WMAPE": round(wmape_c, 4)})

    store_metrics = []
    for s_id, s_sub in test_df.groupby("Store_ID"):
        y_t = s_sub["Units_Sold"].to_numpy(dtype=float)
        y_p = s_sub["pred"].to_numpy(dtype=float)
        wmape_s = float(np.sum(np.abs(y_t - y_p)) / np.sum(y_t))
        store_metrics.append({"Segment_Type": "Store", "Segment": s_id, "WMAPE": round(wmape_s, 4)})

    seg_df = pd.concat([pd.DataFrame(cat_metrics), pd.DataFrame(store_metrics)], ignore_index=True)
    seg_df.to_parquet(eda_data_dir / "baseline_segmented.parquet", index=False)

    # Trailing 28-day mean baseline metrics table
    tm_b_df = pd.DataFrame([tm_metrics])
    tm_b_df.to_parquet(eda_data_dir / "baseline_trailing_mean_metrics.parquet", index=False)

    # Combined baseline comparison table (both baselines, all metrics)
    sn_row = {**metrics, "baseline": "seasonal_naive"}
    tm_row = {**tm_metrics, "baseline": "trailing_28d_mean"}
    comparison_df = pd.DataFrame([sn_row, tm_row])
    comparison_df.to_parquet(eda_data_dir / "baseline_comparison.parquet", index=False)

    # Revenue decomposition table
    rev_decomp.to_parquet(eda_data_dir / "revenue_decomposition.parquet", index=False)

    logger.info("=== Baseline Seasonal-Naive Benchmark (60-Day Horizon) ===")
    logger.info("Overall WMAPE: %.2f%% | MAE: %.3f units | RMSE: %.3f units | Bias: %+.2f%%",
                metrics["WMAPE"] * 100, metrics["MAE"], metrics["RMSE"], metrics["Bias"] * 100)
    for row in cat_metrics:
        logger.info("  Category [%s] WMAPE: %.2f%%", row["Segment"], row["WMAPE"] * 100)

    logger.info("=== Trailing 28-Day Mean Baseline (60-Day Horizon) ===")
    logger.info("Overall WMAPE: %.2f%% | MAE: %.3f units | RMSE: %.3f units | Bias: %+.2f%%",
                tm_metrics["WMAPE"] * 100, tm_metrics["MAE"], tm_metrics["RMSE"], tm_metrics["Bias"] * 100)

    logger.info("=== Demand Classification Breakdown ===")
    dc_counts = demand_df["Demand_Class"].value_counts(normalize=True) * 100
    for cls, pct in dc_counts.items():
        logger.info("  %s: %.1f%% of store-SKU series", cls, pct)

    logger.info("Day 5 EDA execution complete!")


if __name__ == "__main__":
    main()
