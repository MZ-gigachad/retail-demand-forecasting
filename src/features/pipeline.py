
"""Reusable fitted feature pipeline for retail demand forecasting."""

import json
from copy import deepcopy
from pathlib import Path

import pandas as pd

from src.config import CFG, EXTERNAL_DIR
from src.datasets.scalers import fit_series_scalers, lookup_scalers
from src.features.base import prepare
from src.features.build_features import (
    _validate_horizon,
    build_feature_frame,
    make_future_frame,
)
from src.features.business_features import fit_price_reference
from src.features.external_features import fit_climatology
from src.features.model_features import CATEGORICAL_FEATURES


def _normalize_table_dates(table):
    """Preserve datetime precision across Parquet round trips."""

    table = table.copy()

    for col in table.select_dtypes(include=["datetime"]).columns:
        table[col] = table[col].astype("datetime64[ns]")

    return table


class FeaturePipeline:
    """Fit once and reuse frozen feature statistics."""

    VERSION = 1
    UNKNOWN = "__unknown__"

    def __init__(self, cfg=None, horizon=7):

        self.cfg = deepcopy(CFG if cfg is None else cfg)
        self.h = _validate_horizon(horizon)

        self.feature_cfg = self.cfg.get(
            "features", self.cfg
        )

        self.fit_end = None
        self.climatology_ = None
        self.price_reference_ = None
        self.cat_levels_ = None
        self.scalers_ = None
        self.feature_cols_ = None
        self.feature_sets_ = None
        self.global_start_ = None
        self.launch_dates_ = None
        self.product_master_ = None
        self.store_master_ = None

        self.is_fitted_ = False

    def _require_fitted(self):

        if not self.is_fitted_:
            raise RuntimeError("Call fit() before using the pipeline")

    def fit(
        self,
        df,
        fit_end,
        *,
        product_master=None,
        store_master=None,
    ):

        self.is_fitted_ = False
        self.scalers_ = None

        cutoff = pd.Timestamp(fit_end)

        if pd.isna(cutoff):
            raise ValueError("Invalid fit cutoff")

        dates = pd.to_datetime(df["Date"])

        if cutoff > dates.max():
            raise ValueError("Fit cutoff exceeds available data")

        train = prepare(
            df.loc[dates.le(cutoff)].copy()
        )

        if train.empty:
            raise ValueError("Empty training dataset")

        self.fit_end = cutoff
        self.global_start_ = train["Date"].min()

        self.fit_max_date_ = train["Date"].max()
        self.fit_rows_ = len(train)

        if self.fit_max_date_ > self.fit_end:
            raise ValueError("Scaler training cutoff violation")

        self.scalers_ = fit_series_scalers(train)

        keys = ["Store_ID", "Product_ID"]

        self.launch_dates_ = (
            train.groupby(keys, observed=True)["Date"]
            .min()
            .rename("launch_date")
            .reset_index()
        )

        if product_master is None:
            product_master = pd.read_parquet(
                EXTERNAL_DIR / "product_master.parquet"
            )

        if store_master is None:
            store_master = pd.read_parquet(
                EXTERNAL_DIR / "store_master.parquet"
            )

        self.product_master_ = product_master.copy()
        self.store_master_ = store_master.copy()

        self.climatology_ = fit_climatology(
            train,
            fit_end=cutoff,
        )

        self.price_reference_ = fit_price_reference(
            train,
            self.product_master_,
            self.feature_cfg,
            fit_end=cutoff,
        )

        for name in [
            "climatology_",
            "price_reference_",
            "launch_dates_",
            "product_master_",
            "store_master_",
            "scalers_",
        ]:
            setattr(
                self,
                name,
                _normalize_table_dates(getattr(self, name)),
            )

        frame = self._build(train)

        self.feature_cols_ = list(
            frame.attrs["feature_names"]
        )

        self.feature_sets_ = deepcopy(
            frame.attrs["model_feature_sets"]
        )

        self.cat_levels_ = {}

        for col in CATEGORICAL_FEATURES:

            if col not in frame.columns:
                raise ValueError(f"Missing categorical feature: {col}")

            levels = sorted(
                frame[col].dropna().astype(str).unique().tolist()
            )

            if self.UNKNOWN in levels:
                raise ValueError("Reserved unknown category encountered")

            self.cat_levels_[col] = levels

        self.is_fitted_ = True

        return self

    def _launch_lookup(self, df):

        keys = ["Store_ID", "Product_ID"]

        observed = (
            df.groupby(keys, observed=True)["Date"]
            .min()
        )

        fitted = self.launch_dates_.set_index(keys)["launch_date"]

        matched = fitted.reindex(observed.index)

        # Previously unseen series use their observed launch date.
        # This does not modify the frozen fitted launch table.
        matched = matched.fillna(observed)

        return matched

    def _build(self, df, forecast_origin=None):

        data = prepare(df)

        return build_feature_frame(
            data,
            horizon=self.h,
            fit_end=self.fit_end,
            cfg=self.feature_cfg,
            forecast_origin=forecast_origin,
            product_master=self.product_master_,
            store_master=self.store_master_,
            price_reference=self.price_reference_,
            climatology=self.climatology_,
            global_start=self.global_start_,
            launch_dates=self._launch_lookup(data),
            verbose=False,
        )

    def _apply_vocab(self, frame):

        for col, levels in self.cat_levels_.items():

            values = frame[col].astype("string")

            values = values.where(
                values.isin(levels),
                self.UNKNOWN,
            ).fillna(self.UNKNOWN)

            frame[col] = pd.Categorical(
                values,
                categories=levels + [self.UNKNOWN],
            )

        return frame

    def transform(self, df, *, forecast_origin=None):

        self._require_fitted()

        frame = self._build(
            df,
            forecast_origin=forecast_origin,
        )

        if frame.attrs["feature_names"] != self.feature_cols_:
            raise ValueError("Feature schema drift")

        if frame.attrs["model_feature_sets"] != self.feature_sets_:
            raise ValueError("Model feature-set drift")

        frame = self._apply_vocab(frame)

        return frame, list(self.feature_cols_)

    def transform_future(self, history, plan=None):

        self._require_fitted()

        origin = pd.to_datetime(history["Date"]).max()

        if origin < self.fit_end:
            raise ValueError("Forecast origin precedes fit cutoff")

        extended = make_future_frame(
            history,
            horizon_days=self.h,
            plan=plan,
        )

        frame, cols = self.transform(
            extended,
            forecast_origin=origin,
        )

        future = frame.loc[
            frame["Date"].gt(origin)
        ].copy()

        return future, cols

    def encode_category(self, column, values):

        self._require_fitted()

        levels = self.cat_levels_[column]

        mapping = {
            value: index + 1
            for index, value in enumerate(levels)
        }

        return (
            pd.Series(values)
            .astype("string")
            .map(mapping)
            .fillna(0)
            .astype("int32")
        )

    def get_scalers(self, series):

        self._require_fitted()

        if self.scalers_ is None:
            raise RuntimeError("Target scalers are unavailable")

        return lookup_scalers(series, self.scalers_)

    def save(self, folder):

        self._require_fitted()

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)

        tables = {
            "climatology": self.climatology_,
            "price_reference": self.price_reference_,
            "launch_dates": self.launch_dates_,
            "product_master": self.product_master_,
            "store_master": self.store_master_,
        }

        if self.scalers_ is not None:
            tables["series_scalers"] = self.scalers_

        for name, table in tables.items():

            table.to_parquet(
                folder / f"{name}.parquet",
                index=False,
            )

        (folder / "cat_levels.json").write_text(
            json.dumps(
                self.cat_levels_,
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

        manifest = {
            "version": self.VERSION,
            "horizon": self.h,
            "fit_end": self.fit_end.isoformat(),
            "global_start": self.global_start_.isoformat(),
            "feature_cols": self.feature_cols_,
            "feature_sets": self.feature_sets_,
            "config": self.cfg,
            "has_scalers": self.scalers_ is not None,
            "fit_max_date": self.fit_max_date_.isoformat(),
            "fit_rows": self.fit_rows_,
            "scaler_fallback_count": int(
                self.scalers_["fallback_used"].sum()
            ),
            "scaler_series_count": len(self.scalers_),
            "feature_clipping_enabled": False,
            "planned_features_verified": False,
        }

        (folder / "manifest.json").write_text(
            json.dumps(manifest, indent=2, default=str),
            encoding="utf-8",
        )

        return folder

    @classmethod
    def load(cls, folder):

        folder = Path(folder)

        manifest = json.loads(
            (folder / "manifest.json").read_text(
                encoding="utf-8"
            )
        )

        if manifest["version"] != cls.VERSION:
            raise ValueError("Unsupported pipeline version")

        pipeline = cls(
            cfg=manifest["config"],
            horizon=manifest["horizon"],
        )

        pipeline.fit_end = pd.Timestamp(manifest["fit_end"])

        pipeline.global_start_ = pd.Timestamp(
            manifest["global_start"]
        )

        for name in [
            "climatology",
            "price_reference",
            "launch_dates",
            "product_master",
            "store_master",
        ]:

            setattr(
                pipeline,
                name + "_",
                _normalize_table_dates(
                    pd.read_parquet(
                        folder / f"{name}.parquet"
                    )
                ),
            )

        pipeline.cat_levels_ = json.loads(
            (folder / "cat_levels.json").read_text(
                encoding="utf-8"
            )
        )

        pipeline.feature_cols_ = manifest["feature_cols"]
        pipeline.feature_sets_ = manifest["feature_sets"]

        if manifest["has_scalers"]:
            pipeline.scalers_ = pd.read_parquet(
                folder / "series_scalers.parquet"
            )

        pipeline.fit_max_date_ = pd.Timestamp(
            manifest.get("fit_max_date", manifest["fit_end"])
        )

        pipeline.fit_rows_ = manifest.get("fit_rows")

        if pipeline.fit_max_date_ > pipeline.fit_end:
            raise ValueError("Saved pipeline cutoff violation")

        pipeline.is_fitted_ = True

        return pipeline
