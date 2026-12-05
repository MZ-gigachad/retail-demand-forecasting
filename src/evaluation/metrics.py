"""Forecast evaluation metrics: MAE, RMSE, MAPE, WMAPE, and Bias."""
from typing import Dict

import numpy as np


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute MAE."""
    return float(np.mean(np.abs(y_true - y_pred)))

def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute RMSE."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-5) -> float:
    """Compute MAPE in percentage, avoiding divide-by-zero using epsilon."""
    denom = np.where(y_true == 0, epsilon, y_true)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100)

def weighted_mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute WMAPE (sum of absolute errors divided by total actual demand)."""
    total_actual = np.sum(y_true)
    if total_actual == 0:
        return 0.0
    return float((np.sum(np.abs(y_true - y_pred)) / total_actual) * 100)

def forecast_bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Mean Forecast Bias (positive means over-forecasting)."""
    return float(np.mean(y_pred - y_true))

def evaluate_forecasts(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute full evaluation metric dictionary."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    return {
        "MAE": mean_absolute_error(yt, yp),
        "RMSE": root_mean_squared_error(yt, yp),
        "MAPE": mean_absolute_percentage_error(yt, yp),
        "WMAPE": weighted_mean_absolute_percentage_error(yt, yp),
        "Bias": forecast_bias(yt, yp),
    }



"""Forecast evaluation metrics."""

import numpy as np
import pandas as pd


def _arrays(y, p):
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)

    if y.shape != p.shape or y.ndim != 1:
        raise ValueError("Invalid metric input shapes")

    if y.size == 0:
        raise ValueError("Empty metric inputs")

    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Non-finite metric inputs")

    return y, p


def mae(y, p):
    y, p = _arrays(y, p)
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    y, p = _arrays(y, p)
    return float(np.sqrt(np.mean((y - p) ** 2)))


def bias(y, p):
    y, p = _arrays(y, p)
    return float(np.mean(p - y))


def wmape(y, p):
    y, p = _arrays(y, p)
    d = np.abs(y).sum()
    return float(np.abs(y - p).sum() / d) if d > 0 else np.nan


def mape(y, p):
    y, p = _arrays(y, p)
    mask = y > 0

    return (
        float(np.mean(np.abs((y[mask] - p[mask]) / y[mask])) * 100)
        if mask.any()
        else np.nan
    )


def report(df, y="y", p="pred"):
    actual, pred = _arrays(df[y], df[p])

    return {
        "MAE": mae(actual, pred),
        "RMSE": rmse(actual, pred),
        "WMAPE": wmape(actual, pred),
        "MAPE_nonzero": mape(actual, pred),
        "Bias": bias(actual, pred),
        "n": len(actual),
        "zero_share": float((actual == 0).mean()),
    }


def segmented_report(df, by, y="y", p="pred"):
    columns = [by] if isinstance(by, str) else list(by)
    rows = []

    for key, group in df.groupby(
        columns, observed=True, dropna=False
    ):
        key = key if isinstance(key, tuple) else (key,)

        rows.append({
            **dict(zip(columns, key)),
            **report(group, y, p),
        })

    return pd.DataFrame(rows)


def revenue_weighted_report(y, p, price):
    y, p = _arrays(y, p)
    w = np.asarray(price, dtype=np.float64)

    if w.shape != y.shape:
        raise ValueError("Invalid price shape")

    if not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("Invalid price weights")

    if w.sum() <= 0:
        raise ValueError("Zero total price weight")

    error = p - y
    denominator = np.sum(w * np.abs(y))

    return {
        "weighted_MAE": float(
            np.average(np.abs(error), weights=w)
        ),
        "weighted_RMSE": float(
            np.sqrt(np.average(error ** 2, weights=w))
        ),
        "weighted_Bias": float(
            np.average(error, weights=w)
        ),
        "weighted_WMAPE": (
            float(np.sum(w * np.abs(error)) / denominator)
            if denominator > 0
            else np.nan
        ),
    }
