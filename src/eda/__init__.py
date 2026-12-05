"""Exploratory Data Analysis (EDA) module for retail demand forecasting."""
from src.eda.aggregate import (
    agg_by,
    compute_abc_xyz,
    demand_class,
    event_window,
    pareto,
    seasonal_naive,
)
from src.eda.load import KEY, SERIES, analysis_view, load_clean
from src.eda.style import FIG_DIR, PALETTE, save_fig, set_style

__all__ = [
    "PALETTE",
    "FIG_DIR",
    "set_style",
    "save_fig",
    "SERIES",
    "KEY",
    "load_clean",
    "analysis_view",
    "agg_by",
    "pareto",
    "demand_class",
    "event_window",
    "seasonal_naive",
    "compute_abc_xyz",
]
