"""Data loading and analysis view preparation for EDA."""
from pathlib import Path
from typing import List, Optional

import pandas as pd

from src.config import PROCESSED_DIR

SERIES: List[str] = ["Store_ID", "Product_ID"]
KEY: List[str] = ["Date", "Store_ID", "Product_ID"]


def load_clean(path: Optional[Path] = None) -> pd.DataFrame:
    """Load cleaned sales dataset and derive calendar features."""
    target_path = path or (PROCESSED_DIR / "clean_sales.parquet")
    if not target_path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found at {target_path}")

    df = pd.read_parquet(target_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df["dow"] = df["Date"].dt.dayofweek  # 0 = Monday, 6 = Sunday
    df["Day_Name"] = df["Date"].dt.day_name()
    df["Weekend"] = (df["dow"] >= 5).astype("int8")
    df["Month"] = df["Date"].dt.month
    df["Month_Name"] = df["Date"].dt.strftime("%b")
    df["Year"] = df["Date"].dt.year
    df["Week"] = df["Date"].dt.isocalendar().week.astype(int)
    return df


def analysis_view(df: pd.DataFrame) -> pd.DataFrame:
    """Filter rows that represent unadulterated empirical observations for headline statistics."""
    mask = (
        (df["Row_Created"] == 0)
        & (df["Units_Imputed"] == 0)
        & (df["Negative_Fixed"] == 0)
    )
    return df[mask].copy()
