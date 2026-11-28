"""Exploratory Data Analysis (EDA) module for retail demand forecasting."""
from src.eda.style import PALETTE, FIG_DIR, set_style, save_fig
from src.eda.load import SERIES, KEY, load_clean, analysis_view
from src.eda.aggregate import (
    agg_by,
    pareto,
    demand_class,
    event_window,
    seasonal_naive,
    compute_abc_xyz,
)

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
