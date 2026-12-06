"""Reusable Prophet forecasting wrapper with temporal validation."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from prophet import Prophet
from prophet.serialize import model_from_json, model_to_json

from src.config import CFG

DEFAULT_PARAMS = {
    "growth": "linear",
    "weekly_seasonality": True,
    "yearly_seasonality": 10,
    "daily_seasonality": False,
    "seasonality_mode": "additive",
    "changepoint_prior_scale": 0.05,
    "changepoint_range": 0.8,
    "seasonality_prior_scale": 10.0,
    "holidays_prior_scale": 10.0,
    "interval_width": 0.8,
    "uncertainty_samples": 500,
}


class ProphetForecaster:
    """Reusable Prophet model with backward-compatible prediction."""

    def __init__(
        self,
        params=None,
        holidays=None,
        regressors=None,
        *,
        config=None,
        variant="calendar_only",
        seed=42,
    ):
        if params is not None and config is not None:
            raise ValueError("Use params or config, not both")

        self.config = dict(config or params or {})

        self.params = {
            **DEFAULT_PARAMS,
            **self.config,
        }

        self.holidays = (
            holidays.copy()
            if holidays is not None else None
        )

        self.regressors = list(regressors or [])
        self.variant = variant
        self.seed = int(seed)

        if len(set(self.regressors)) != len(self.regressors):
            raise ValueError("Duplicate regressors")

        if {"ds", "y", "y_raw", "y_clean"} & set(self.regressors):
            raise ValueError("Target columns cannot be regressors")

        if self.params["growth"] != "linear":
            raise ValueError("Only linear growth is supported")

        if self.params["uncertainty_samples"] <= 0:
            raise ValueError("Uncertainty samples must be positive")

        self.model = None
        self.fit_end = None
        self.fit_seconds = 0.0
        self.predict_seconds = 0.0
        self.n_changepoints = 0
        self.n_active_changepoints = 0
        self.negative_predictions = 0
        self.interval_adjustments = 0

    def _validate(self, frame, training=False):
        required = ["ds"] + self.regressors

        if training:
            required.append("y")

        missing = set(required) - set(frame.columns)

        if missing:
            raise ValueError(f"Missing columns: {missing}")

        data = frame[required].copy()

        if data.empty:
            raise ValueError("Empty input")

        data["ds"] = pd.to_datetime(
            data["ds"], errors="raise"
        )

        if data["ds"].isna().any():
            raise ValueError("Missing dates")

        if data["ds"].dt.tz is not None:
            raise ValueError("Timezone-aware dates not supported")

        if not data["ds"].eq(
            data["ds"].dt.normalize()
        ).all():
            raise ValueError("Expected daily timestamps")

        if (
            not data["ds"].is_unique
            or not data["ds"].is_monotonic_increasing
        ):
            raise ValueError("Dates must be strictly increasing")

        for col in required:
            if col == "ds":
                continue

            data[col] = pd.to_numeric(
                data[col], errors="raise"
            )

            if not np.isfinite(
                data[col].to_numpy(dtype="float64")
            ).all():
                raise ValueError(f"Non-finite values in {col}")

        if training:
            if len(data) < 2:
                raise ValueError("Insufficient training observations")

            if data["y"].lt(0).any():
                raise ValueError("Negative training targets")

        return data

    def fit(self, df, *, origin=None):
        history = self._validate(df, training=True)

        if origin is not None:
            if history["ds"].max() > pd.Timestamp(origin):
                raise ValueError("Training data exceeds origin")

        model = Prophet(
            holidays=self.holidays,
            **self.params,
        )

        for regressor in self.regressors:
            model.add_regressor(regressor)

        started = time.perf_counter()

        model.fit(history, seed=self.seed)

        self.fit_seconds = time.perf_counter() - started
        self.model = model
        self.fit_end = history["ds"].max()
        self.n_changepoints = len(model.changepoints)

        delta = np.asarray(
            model.params.get("delta", [])
        )

        self.n_active_changepoints = int(
            (np.abs(delta).mean(axis=0) > 1e-6).sum()
        ) if delta.size else 0

        return self

    def _predict_raw(self, future):
        started = time.perf_counter()

        state = np.random.get_state()

        try:
            np.random.seed(self.seed)
            result = self.model.predict(future)
        finally:
            np.random.set_state(state)

        self.predict_seconds = (
            time.perf_counter() - started
        )

        return result

    def predict(self, future=None, *, periods=None):
        if self.model is None:
            raise RuntimeError("Model has not been fitted")

        # Preserve the Week 1 prediction interface.
        if future is None or isinstance(future, int):
            if future is not None and periods is not None:
                raise ValueError("Specify periods only once")

            count = (
                future if future is not None
                else periods if periods is not None
                else 30
            )

            if not isinstance(count, int) or count <= 0:
                raise ValueError("Periods must be positive")

            if self.regressors:
                raise ValueError(
                    "Explicit future regressors are required"
                )

            dates = self.model.make_future_dataframe(
                periods=count,
                freq="D",
                include_history=True,
            )

            raw = self._predict_raw(dates)

            return raw[
                ["ds", "yhat", "yhat_lower", "yhat_upper"]
            ].copy()

        if periods is not None:
            raise ValueError("Use future dates or periods")

        future = self._validate(future)

        if future["ds"].le(self.fit_end).any():
            raise ValueError(
                "Forecast dates must follow training cutoff"
            )

        raw = self._predict_raw(future)

        result = raw[
            ["ds", "yhat", "yhat_lower", "yhat_upper"]
        ].rename(columns={
            "yhat": "pred",
            "yhat_lower": "pred_lo",
            "yhat_upper": "pred_hi",
        }).copy()

        cols = ["pred", "pred_lo", "pred_hi"]

        if not np.isfinite(
            result[cols].to_numpy()
        ).all():
            raise ValueError("Non-finite predictions")

        self.negative_predictions = int(
            result["pred"].lt(0).sum()
        )

        result[cols] = result[cols].clip(lower=0)

        self.interval_adjustments = int((
            result["pred_lo"].gt(result["pred"])
            | result["pred_hi"].lt(result["pred"])
        ).sum())

        result["pred_lo"] = np.minimum(
            result["pred_lo"], result["pred"]
        )

        result["pred_hi"] = np.maximum(
            result["pred_hi"], result["pred"]
        )

        for col in (
            "trend",
            "weekly",
            "yearly",
            "holidays",
            "additive_terms",
            "multiplicative_terms",
            "extra_regressors_additive",
            "extra_regressors_multiplicative",
        ):
            if col in raw.columns:
                result[col] = raw[col].to_numpy()

        return result

    def backtest_one(
        self,
        df_level,
        block,
        *,
        allow_conditional=False,
    ):
        data = df_level.copy()

        data["ds"] = pd.to_datetime(
            data["ds"], errors="raise"
        )

        if (
            data["ds"].isna().any()
            or not data["ds"].is_unique
            or not data["ds"].is_monotonic_increasing
        ):
            raise ValueError("Dates must be strictly increasing")

        origin = pd.Timestamp(block["origin"])
        start = pd.Timestamp(block["start"])
        end = pd.Timestamp(block["end"])

        if (
            start != origin + pd.Timedelta(days=1)
            or end != origin + pd.Timedelta(days=30)
        ):
            raise ValueError("Invalid 30-day block")

        val_start = pd.Timestamp(CFG["split"]["val_start"])
        val_end = pd.Timestamp(CFG["split"]["val_end"])

        if start < val_start or end > val_end:
            raise PermissionError(
                "Backtest must remain within validation"
            )

        if data["ds"].gt(val_end).any():
            raise PermissionError(
                "Development data exceeds validation period"
            )

        if "split" in data.columns:
            if data["split"].eq("test").any():
                raise PermissionError("Test rows are forbidden")

        if self.regressors and not allow_conditional:
            raise PermissionError(
                "External regressors require explicit conditional evaluation"
            )

        history = data.loc[
            data["ds"].le(origin)
        ].copy()

        future = data.loc[
            data["ds"].between(start, end),
            ["ds"] + self.regressors,
        ].copy()

        expected = pd.date_range(start, end, freq="D")

        if not pd.DatetimeIndex(
            future["ds"]
        ).equals(expected):
            raise ValueError("Incomplete forecast block")

        if history.empty or history["ds"].max() != origin:
            raise ValueError("History does not reach origin")

        identifiers = {}

        for col in (
            "unique_id", "level", "Store_ID", "Product_ID"
        ):
            if col in data.columns:
                if data[col].nunique(dropna=False) != 1:
                    raise ValueError(f"Multiple values in {col}")

                identifiers[col] = data[col].iloc[0]

        self.fit(history, origin=origin)

        result = self.predict(future).rename(
            columns={"ds": "Date"}
        )

        for col, value in identifiers.items():
            result[col] = value

        result["origin"] = origin
        result["forecast_origin"] = origin
        result["block"] = int(block["block"])

        result["lead_time"] = (
            result["Date"] - origin
        ).dt.days

        result["bucket"] = np.select(
            [
                result["lead_time"].le(7),
                result["lead_time"].le(14),
            ],
            ["1-7", "8-14"],
            default="15-30",
        )

        # Shared evaluation routing, not actual model horizon.
        result["h_model"] = np.select(
            [
                result["lead_time"].le(7),
                result["lead_time"].le(14),
            ],
            [7, 14],
            default=30,
        )

        result["forecast_horizon"] = 30
        result["split"] = "val"
        result["model"] = "prophet"
        result["variant"] = self.variant
        result["fallback"] = 0
        result["conditional"] = bool(self.regressors)

        assert len(result) == 30
        assert result["lead_time"].tolist() == list(range(1, 31))

        return result

    def save(self, path):
        if self.model is None:
            raise RuntimeError("Model has not been fitted")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        path.write_text(
            model_to_json(self.model),
            encoding="utf-8",
        )

        metadata = {
            "params": self.params,
            "regressors": self.regressors,
            "variant": self.variant,
            "seed": self.seed,
            "fit_end": str(self.fit_end),
            "fit_seconds": self.fit_seconds,
            "n_changepoints": self.n_changepoints,
            "n_active_changepoints": self.n_active_changepoints,
        }

        path.with_suffix(".meta.json").write_text(
            json.dumps(metadata, indent=2) + "\n",
            encoding="utf-8",
        )

        return path

    @classmethod
    def load(cls, path):
        path = Path(path)

        model = model_from_json(
            path.read_text(encoding="utf-8")
        )

        metadata = json.loads(
            path.with_suffix(".meta.json").read_text(
                encoding="utf-8"
            )
        )

        instance = cls(
            params=metadata["params"],
            holidays=model.holidays,
            regressors=metadata["regressors"],
            variant=metadata["variant"],
            seed=metadata["seed"],
        )

        instance.model = model
        instance.fit_end = pd.Timestamp(metadata["fit_end"])
        instance.fit_seconds = metadata["fit_seconds"]
        instance.n_changepoints = metadata["n_changepoints"]

        instance.n_active_changepoints = metadata[
            "n_active_changepoints"
        ]

        if model.history["ds"].max() != instance.fit_end:
            raise ValueError("Serialized training cutoff mismatch")

        return instance
