"""Validation diagnostics for rolling Prophet forecasts."""

import json
import logging

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, REPORTS_DIR
from src.evaluation.backtest import score
from src.models.prophet_batch import series_params
from src.models.prophet_model import ProphetForecaster

OUT = REPORTS_DIR / "figures" / "prophet"
VARIANT = "rolling_calendar_only"
LEVELS = [
    "total", "category", "store",
    "store_category", "series",
]


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()
    fig.savefig(
        OUT / f"{name}.png",
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"[SAVED] {name}.png")


def residual_acf(values, max_lag=35):
    x = np.asarray(values, dtype=float)

    if not np.isfinite(x).all():
        raise ValueError("Nonfinite residuals")

    x = x - x.mean()
    denominator = np.dot(x, x)

    if denominator == 0:
        return np.full(max_lag + 1, np.nan)

    return np.array([
        np.dot(x[:len(x)-lag], x[lag:]) / denominator
        if lag < len(x) else np.nan
        for lag in range(max_lag + 1)
    ])


def block_totals(frame):
    keys = ["unique_id", "block"]

    if frame.duplicated(keys + ["Date"]).any():
        raise ValueError("Duplicate daily rows")

    if not frame.groupby(keys).size().eq(30).all():
        raise ValueError("Incomplete block")

    return frame.groupby(
        keys, as_index=False
    )[["y_raw", "pred"]].sum()


def coverage_table(frame, groups):
    data = frame.copy()

    data["inside"] = (
        data["y_raw"].ge(data["pred_lo"])
        & data["y_raw"].le(data["pred_hi"])
    )

    data["width"] = data["pred_hi"] - data["pred_lo"]

    result = data.groupby(groups).agg(
        coverage=("inside", "mean"),
        mean_width=("width", "mean"),
        n=("inside", "size"),
    ).reset_index()

    result["nominal_coverage"] = 0.9
    result["coverage_gap"] = result["coverage"] - 0.9

    return result


def main():
    plt.style.use("seaborn-v0_8-whitegrid")

    plt.rcParams.update({
        "figure.figsize": (12, 5),
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "font.size": 10,
    })

    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    logging.getLogger("prophet").setLevel(logging.WARNING)

    root = PROCESSED_DIR / "prophet"

    forecast = pd.read_parquet(
        PROCESSED_DIR / "forecasts" / "prophet"
        / f"{VARIANT}_val.parquet"
    )

    assert len(forecast) == 10080
    assert forecast["split"].eq("val").all()
    assert forecast["fallback"].eq(0).all()

    forecast["Date"] = pd.to_datetime(forecast["Date"])

    assert forecast["Date"].max() == pd.Timestamp(
        "2015-09-18"
    )

    assert not forecast.duplicated(
        ["level", "unique_id", "Date"]
    ).any()

    forecast["residual"] = (
        forecast["y_raw"] - forecast["pred"]
    )

    forecast["weekday"] = forecast["Date"].dt.day_name()

    boundaries = forecast.groupby(
        "block"
    )["Date"].min().sort_values()

    print("===== FORECAST QUALITY =====")

    chosen = pd.concat([
        forecast.loc[forecast["level"].eq("total")],
        forecast.loc[forecast["level"].eq("category")],
        forecast.loc[
            forecast["level"].eq("store")
            & forecast["unique_id"].isin(
                sorted(
                    forecast.loc[
                        forecast["level"].eq("store"),
                        "unique_id",
                    ].unique()
                )[:3]
            )
        ],
    ])

    for uid, group in chosen.groupby("unique_id"):
        group = group.sort_values("Date")

        fig, ax = plt.subplots()

        ax.plot(
            group["Date"], group["y_raw"],
            label="Actual", color="#334155",
        )

        ax.plot(
            group["Date"], group["pred"],
            label="Prophet", color="#0d9488",
        )

        ax.fill_between(
            group["Date"],
            group["pred_lo"],
            group["pred_hi"],
            alpha=0.18,
            color="#0d9488",
            label="90% prediction interval",
        )

        for date in boundaries.iloc[1:]:
            ax.axvline(
                date, linestyle="--",
                color="gray", alpha=0.6,
            )

        ax.set_title(f"Rolling validation: {uid}")
        ax.set_ylabel("Daily units sold")
        ax.legend()

        safe = "".join(
            c if c.isalnum() else "_"
            for c in str(uid)
        )

        save(fig, f"forecast_{safe}")

    lead = pd.read_csv(
        REPORTS_DIR / "prophet_rolling_by_lead.csv"
    )

    lead = lead.loc[lead["model"].eq("prophet")]

    fig, ax = plt.subplots()

    for level, group in lead.groupby("level"):
        group = group.sort_values("lead_time")

        ax.plot(
            group["lead_time"],
            group["WMAPE"] * 100,
            label=level,
        )

    ax.set_title("Forecast error by lead time")
    ax.set_xlabel("Lead time (days)")
    ax.set_ylabel("WMAPE (%)")
    ax.legend()

    save(fig, "error_by_lead")

    blocks = pd.read_csv(
        REPORTS_DIR / "prophet_rolling_by_block.csv"
    )

    blocks = blocks.loc[blocks["model"].eq("prophet")]

    pivot = blocks.pivot(
        index="block",
        columns="level",
        values="WMAPE",
    ) * 100

    ax = pivot.plot(kind="bar", figsize=(12, 5))
    ax.set_title("Forecast error across validation blocks")
    ax.set_ylabel("WMAPE (%)")
    ax.set_xlabel("Validation block")

    save(ax.figure, "error_by_block")

    selected = forecast.loc[
        forecast["level"].eq("series")
    ].copy()

    totals = block_totals(selected)

    assert len(totals) == 160

    totals.to_csv(
        REPORTS_DIR / "prophet_30day_totals.csv",
        index=False,
    )

    fig, ax = plt.subplots(figsize=(7, 7))

    ax.scatter(
        totals["y_raw"], totals["pred"],
        alpha=0.65, color="#0d9488",
    )

    limit = max(
        totals["y_raw"].max(),
        totals["pred"].max(),
    )

    ax.plot(
        [0, limit], [0, limit],
        linestyle="--", color="gray",
    )

    ax.set_title("Selected series: 30-day totals")
    ax.set_xlabel("Actual units")
    ax.set_ylabel("Predicted units")

    save(fig, "selected_30day_scatter")

    print("===== RESIDUAL DIAGNOSTICS =====")

    residual_records = []
    acf_records = []

    for level, group in forecast.groupby("level"):
        residual = group["residual"]

        residual_records.append({
            "level": level,
            "mean": residual.mean(),
            "std": residual.std(),
            "median": residual.median(),
            "skew": residual.skew(),
            "excess_kurtosis": residual.kurt(),
            "n": len(group),
        })

        fig, ax = plt.subplots()

        ax.hist(
            residual, bins=40,
            color="#0d9488", alpha=0.8,
        )

        ax.axvline(0, color="gray", linestyle="--")
        ax.set_title(f"Residual distribution: {level}")
        ax.set_xlabel("Actual minus predicted units")

        save(fig, f"residual_hist_{level}")

        daily = group.groupby(
            "Date"
        )["residual"].mean().sort_index()

        fig, ax = plt.subplots()

        ax.plot(daily.index, daily.values)
        ax.axhline(0, color="gray", linestyle="--")

        for date in boundaries.iloc[1:]:
            ax.axvline(
                date, color="gray",
                linestyle="--", alpha=0.5,
            )

        ax.set_title(f"Daily mean residual: {level}")
        ax.set_ylabel("Actual minus predicted units")

        save(fig, f"residual_time_{level}")

        # Calculate ACF within each series, never across
        # concatenated series boundaries.
        correlations = []

        for uid, series in group.groupby("unique_id"):
            series = series.sort_values("Date")

            acf = residual_acf(
                series["residual"], max_lag=35
            )

            correlations.append(acf)

            for lag, value in enumerate(acf):
                acf_records.append({
                    "level": level,
                    "unique_id": uid,
                    "lag": lag,
                    "acf": value,
                })

        average = pd.DataFrame(
            correlations
        ).mean(axis=0)

        fig, ax = plt.subplots()

        ax.bar(
            np.arange(36),
            average,
            color="#0d9488",
        )

        ax.axhline(0, color="gray")
        ax.set_title(f"Mean within-series residual ACF: {level}")
        ax.set_xlabel("Lag (days)")
        ax.set_ylabel("Autocorrelation")

        save(fig, f"residual_acf_{level}")

    pd.DataFrame(residual_records).to_csv(
        REPORTS_DIR / "prophet_residual_summary.csv",
        index=False,
    )

    pd.DataFrame(acf_records).to_csv(
        REPORTS_DIR / "prophet_residual_acf.csv",
        index=False,
    )

    weekdays = [
        "Monday", "Tuesday", "Wednesday",
        "Thursday", "Friday", "Saturday", "Sunday",
    ]

    weekday = forecast.groupby(
        ["level", "weekday"]
    )["residual"].agg(
        ["mean", "median", "count"]
    ).reset_index()

    weekday.to_csv(
        REPORTS_DIR / "prophet_residual_weekday.csv",
        index=False,
    )

    for level, group in weekday.groupby("level"):
        values = group.set_index(
            "weekday"
        )["mean"].reindex(weekdays)

        fig, ax = plt.subplots()

        ax.bar(values.index, values.values)
        ax.axhline(0, color="gray")
        ax.tick_params(axis="x", rotation=30)
        ax.set_title(f"Residual by weekday: {level}")

        save(fig, f"residual_weekday_{level}")

    print("===== DEMAND CLASS AND EVENT DIAGNOSTICS =====")

    classes = pd.read_parquet(
        root / "training_series_classes.parquet"
    )

    keys = ["Store_ID", "Product_ID"]

    selected = selected.merge(
        classes[keys + ["demand_class", "abc_class"]],
        on=keys,
        validate="many_to_one",
    )

    assert len(selected) == 4800

    clean = pd.read_parquet(
        PROCESSED_DIR / "clean_sales.parquet",
        columns=[
            "Date", "Store_ID", "Product_ID",
            "Promotion", "Festival_Window",
        ],
        filters=[
            ("Date", ">=", pd.Timestamp("2015-05-22")),
            ("Date", "<=", pd.Timestamp("2015-09-18")),
        ],
    )

    selected = selected.merge(
        clean,
        on=["Date"] + keys,
        validate="one_to_one",
    )

    assert len(selected) == 4800

    segment_records = []

    for dimension in [
        "demand_class", "abc_class",
        "Promotion", "Festival_Window",
    ]:
        for value, group in selected.groupby(dimension):
            for model in [
                "prophet", "seasonal_naive",
                "trailing_mean_28", "same_dow_mean_4w",
            ]:
                temp = group.copy()

                if model != "prophet":
                    temp["pred"] = temp[model]

                segment_records.append({
                    "dimension": dimension,
                    "value": str(value),
                    "model": model,
                    **score(temp, target="y_raw"),
                })

    segments = pd.DataFrame(segment_records)

    segments.to_csv(
        REPORTS_DIR / "prophet_diagnostic_segments.csv",
        index=False,
    )

    print(
        segments.loc[
            segments["dimension"].eq("demand_class"),
            ["value", "model", "WMAPE", "n"],
        ].to_string(index=False)
    )

    for dimension in ["Promotion", "Festival_Window"]:
        event = selected.groupby(
            dimension
        )["residual"].agg(
            ["mean", "median", "std", "count"]
        )

        event.to_csv(
            REPORTS_DIR / f"prophet_residual_{dimension}.csv"
        )

        fig, ax = plt.subplots()

        ax.bar(
            event.index.astype(str),
            event["mean"],
        )

        ax.axhline(0, color="gray")
        ax.set_title(f"Selected-series residual: {dimension}")
        ax.set_ylabel("Mean residual")

        save(fig, f"residual_{dimension}")

    print("===== INTERVAL COVERAGE =====")

    coverage = coverage_table(forecast, ["level"])

    lead_coverage = coverage_table(
        forecast, ["level", "lead_time"]
    )

    block_coverage = coverage_table(
        forecast, ["level", "block"]
    )

    coverage.to_csv(
        REPORTS_DIR / "prophet_diagnostic_coverage.csv",
        index=False,
    )

    lead_coverage.to_csv(
        REPORTS_DIR / "prophet_coverage_by_lead.csv",
        index=False,
    )

    block_coverage.to_csv(
        REPORTS_DIR / "prophet_coverage_by_block.csv",
        index=False,
    )

    fig, ax = plt.subplots()

    for level, group in lead_coverage.groupby("level"):
        group = group.sort_values("lead_time")

        ax.plot(
            group["lead_time"],
            group["coverage"] * 100,
            label=level,
        )

    ax.axhline(
        90, color="gray",
        linestyle="--", label="Nominal 90%",
    )

    ax.set_title("Prediction interval coverage by lead time")
    ax.set_xlabel("Lead time (days)")
    ax.set_ylabel("Empirical coverage (%)")
    ax.set_ylim(0, 105)
    ax.legend()

    save(fig, "coverage_by_lead")

    print(coverage.to_string(index=False))

    print("===== COMPONENT DIAGNOSTICS =====")

    origin = pd.Timestamp("2015-08-19")
    end = pd.Timestamp("2015-09-18")

    levels = pd.read_parquet(
        root / "levels_cohort.parquet",
        filters=[("ds", "<=", origin)],
    )

    individuals = pd.read_parquet(
        root / "series_selected_cohort.parquet",
        filters=[("ds", "<=", origin)],
    )

    holidays = pd.read_parquet(
        root / "holidays_normalized.parquet"
    )

    history = pd.concat(
        [levels, individuals],
        ignore_index=True,
    )

    assert history["ds"].max() <= origin

    component_records = []
    holiday_records = []

    # One deterministic representative per level type.
    for level in LEVELS:
        subset = history.loc[
            history["level"].eq(level)
        ]

        uid = sorted(subset["unique_id"].unique())[0]

        hist = subset.loc[
            subset["unique_id"].eq(uid)
        ].sort_values("ds")

        params = {
            **series_params(level, hist),
            "interval_width": 0.9,
            "uncertainty_samples": 1000,
        }

        wrapper = ProphetForecaster(
            params=params,
            holidays=holidays,
            regressors=[],
            variant=VARIANT,
        )

        wrapper.fit(hist[["ds", "y"]])

        assert wrapper.fit_end == origin

        model = wrapper.model

        future = pd.DataFrame({
            "ds": pd.date_range(
                hist["ds"].min(), end
            )
        })

        components = model.predict(future)

        fig = model.plot_components(components)

        save(fig, f"components_{level}")

        weekly = components.groupby(
            components["ds"].dt.dayofweek
        )["weekly"].mean()

        yearly_amplitude = (
            components["yearly"].max()
            - components["yearly"].min()
            if "yearly" in components else 0.0
        )

        component_records.append({
            "level": level,
            "unique_id": uid,
            "weekly_peak": weekdays[int(weekly.idxmax())],
            "weekly_trough": weekdays[int(weekly.idxmin())],
            "weekly_amplitude": weekly.max() - weekly.min(),
            "yearly_amplitude": yearly_amplitude,
            "regressor_count": 0,
            "training_cutoff": str(origin.date()),
        })

        for name in model.train_holiday_names:
            if name in components:
                values = components[name]

                holiday_records.append({
                    "level": level,
                    "unique_id": uid,
                    "holiday": name,
                    "min_effect": values.min(),
                    "max_effect": values.max(),
                })

    component_table = pd.DataFrame(component_records)

    component_table.to_csv(
        REPORTS_DIR / "prophet_component_summary.csv",
        index=False,
    )

    pd.DataFrame(holiday_records).to_csv(
        REPORTS_DIR / "prophet_holiday_effects.csv",
        index=False,
    )

    print(component_table.to_string(index=False))

    print("===== FINDINGS =====")

    overall = pd.read_csv(
        REPORTS_DIR / "prophet_rolling_metrics.csv"
    )

    lines = [
        "# Prophet validation diagnostics",
        "",
        "## Evaluation protocol",
        "",
        "Four rolling origins; 84 series per origin.",
        "All metrics use raw recorded sales.",
        "Held-out test targets were not loaded.",
        "",
        "## Performance against statistical baselines",
        "",
    ]

    for level, group in overall.groupby("level"):
        p = group.loc[
            group["model"].eq("prophet")
        ].iloc[0]

        best = group.loc[
            group["model"].ne("prophet")
        ].sort_values("WMAPE").iloc[0]

        lines.append(
            f"- {level}: Prophet WMAPE "
            f"{p['WMAPE'] * 100:.2f}%; "
            f"best baseline {best['model']} "
            f"{best['WMAPE'] * 100:.2f}%."
        )

    lines.extend([
        "",
        "## Weekly and yearly components",
        "",
    ])

    for row in component_records:
        lines.append(
            f"- {row['level']} ({row['unique_id']}): "
            f"weekly peak {row['weekly_peak']}, "
            f"trough {row['weekly_trough']}; "
            f"weekly amplitude {row['weekly_amplitude']:.3f}, "
            f"yearly amplitude {row['yearly_amplitude']:.3f}."
        )

    lines.extend([
        "",
        "## Uncertainty coverage",
        "",
    ])

    for _, row in coverage.iterrows():
        lines.append(
            f"- {row['level']}: "
            f"{row['coverage'] * 100:.2f}% empirical "
            "coverage against nominal 90%."
        )

    lines.extend([
        "",
        "## Strengths and limitations",
        "",
        "- Prophet is competitive for total and store demand.",
        "- Individual demand remains difficult; compare demand classes.",
        "- All five levels under-cover their nominal intervals.",
        "- Negative forecasts require clipping at zero.",
        "- Residual ACF is calculated within each series.",
        "- Component plots use one representative per level.",
        "- Holiday uplift was injected during data preparation.",
        "- Holiday components are not causal evidence.",
        "- Promotion and price regressors are excluded from this variant.",
        "- Event residual analysis is retrospective, not a model input.",
        "- Day 5 EDA comparison requires visual review.",
        "- Final interval calibration is deferred to Day 14.",
        "",
        "## Implications for LSTM and CatBoost",
        "",
        "Evaluate intermittent-demand behavior, calendar features,",
        "recent-history signals, suitable count losses, and bias.",
        "Use matched validation rows for all model comparisons.",
    ])

    (REPORTS_DIR / "prophet_diagnostic_findings.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    images = sorted(OUT.glob("*.png"))

    assert len(images) >= 30
    assert all(p.stat().st_size > 1000 for p in images)

    summary = {
        "status": "diagnostics_generated",
        "validation_rows": len(forecast),
        "selected_block_totals": len(totals),
        "component_refits": len(component_records),
        "figures": len(images),
        "residual_acf_max_lag": 35,
        "nominal_coverage": 0.9,
        "future_external_regressors": [],
        "test_targets_loaded": False,
        "manual_visual_review_pending": True,
        "production_intervals_calibrated": False,
    }

    (REPORTS_DIR / "prophet_diagnostic_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))
    print("ALL TASK 8 GENERATION CHECKS PASSED")


if __name__ == "__main__":
    main()
