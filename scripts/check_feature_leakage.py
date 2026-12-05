
"""Feature leakage and serving parity verification."""

import gc
import json
import time

import numpy as np
import pandas as pd

from scripts.check_dataset_leakage import (
    RESULTS,
    check,
)
from src.config import (
    CFG,
    MODELS_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
)
from src.features.pipeline import FeaturePipeline
from src.features.registry import REGISTRY

KEYS = ["Date", "Store_ID", "Product_ID"]
SERIES = ["Store_ID", "Product_ID"]


def sorted_frame(frame):

    return frame.sort_values(
        SERIES + ["Date"]
    ).reset_index(drop=True)


def compare(a, b, exact=True):

    pd.testing.assert_frame_equal(
        sorted_frame(a),
        sorted_frame(b),
        check_dtype=False,
        check_exact=exact,
        rtol=1e-6,
        atol=1e-6,
    )


def main():

    RESULTS.clear()

    started = time.perf_counter()

    cutoff = pd.Timestamp(
        CFG["split"]["train_end"]
    )

    print("=== LOADING AUDIT SAMPLE ===")

    full = pd.read_parquet(
        PROCESSED_DIR / "clean_sales.parquet"
    )


    # Select a reproducible sample with sufficient price diversity.
    training = full.loc[
        full["Date"].le(cutoff)
    ].copy()

    counts = (
        training.groupby(SERIES, observed=True)
        .size()
        .rename("n")
        .reset_index()
    )

    prices = (
        training.loc[
            training["Price_Imputed"].eq(0)
            & training["Price"].gt(0)
        ]
        .groupby(
            SERIES + ["Category"],
            observed=True,
        )["Price"]
        .median()
        .rename("median_price")
        .reset_index()
    )

    eligible = counts.merge(
        prices,
        on=SERIES,
        validate="one_to_one",
    )

    eligible = eligible.loc[
        eligible["n"].ge(400)
    ].copy()

    eligible = eligible.sort_values(
        SERIES
    ).sample(frac=1, random_state=42)

    selected = None

    for category, group in eligible.groupby(
        "Category", observed=True
    ):

        candidates = (
            group.drop_duplicates("Product_ID")
            .drop_duplicates("median_price")
        )

        if len(candidates) >= 12:

            selected = candidates.head(12)[SERIES].copy()

            print("Audit category:", category)
            print("Distinct sampled products: 12")
            print("Distinct median prices: 12")

            break

    assert selected is not None, (
        "No category has enough distinct eligible products"
    )

    del training, counts, prices, eligible
    gc.collect()

    sample = full.merge(
        selected,
        on=SERIES,
        how="inner",
        validate="many_to_one",
    )

    sample = sorted_frame(sample)

    del full
    gc.collect()

    saved = FeaturePipeline.load(
        MODELS_DIR / "pipeline_dev" / "h7"
    )

    products = saved.product_master_.loc[
        saved.product_master_["Product_ID"].isin(
            sample["Product_ID"]
        )
    ].copy()

    stores = saved.store_master_.loc[
        saved.store_master_["Store_ID"].isin(
            sample["Store_ID"]
        )
    ].copy()

    print(f"Sample observations: {len(sample):,}")
    print(f"Sample series: {len(selected)}")
    print(f"Fit cutoff: {cutoff.date()}")

    def fit_pipeline(data, h):

        return FeaturePipeline(
            CFG, horizon=h
        ).fit(
            data,
            fit_end=cutoff,
            product_master=products,
            store_master=stores,
        )

    def future_poisoning():

        poisoned = sample.copy()

        mask = poisoned["Date"].gt(cutoff)

        assert mask.any()

        poisoned.loc[
            mask, "Units_Sold"
        ] = (
            poisoned.loc[
                mask, "Units_Sold"
            ] * 7 + 13
        )

        poisoned.loc[
            mask, "Temperature"
        ] += 100

        poisoned.loc[
            mask, "Rainfall_mm"
        ] += 100

        poisoned.loc[
            mask, "Price"
        ] *= 5

        poisoned.loc[
            mask, "Regular_Price"
        ] *= 5

        poisoned.loc[
            mask, "Promotion"
        ] = 1 - poisoned.loc[
            mask, "Promotion"
        ]

        for h in [7, 14, 30]:

            print(f"  Testing future poisoning H{h}")

            a = fit_pipeline(sample, h)
            b = fit_pipeline(poisoned, h)

            for attr in [
                "climatology_",
                "price_reference_",
                "launch_dates_",
                "scalers_",
            ]:

                pd.testing.assert_frame_equal(
                    getattr(a, attr),
                    getattr(b, attr),
                    check_exact=True,
                )

            assert a.cat_levels_ == b.cat_levels_
            assert a.feature_cols_ == b.feature_cols_
            assert a.feature_sets_ == b.feature_sets_
            assert a.global_start_ == b.global_start_
            assert a.fit_rows_ == b.fit_rows_
            assert a.fit_max_date_ <= cutoff
            assert b.fit_max_date_ <= cutoff

            fa, ca = a.transform(sample)
            fb, cb = b.transform(poisoned)

            assert ca == cb

            deployable = [
                name for name in ca
                if REGISTRY[name].availability
                in {"K", "H", "S"}
            ]

            assert deployable

            columns = KEYS + [
                "Units_Sold"
            ] + deployable

            # Also verify every feature when transformation
            # is restricted to the training period.
            ta, _ = a.transform(
                sample.loc[sample["Date"].le(cutoff)]
            )

            tb, _ = b.transform(
                poisoned.loc[poisoned["Date"].le(cutoff)]
            )

            compare(
                ta[KEYS + ["Units_Sold"] + ca],
                tb[KEYS + ["Units_Sold"] + ca],
            )

            del ta, tb

            compare(
                fa.loc[
                    fa["Date"].le(cutoff),
                    columns,
                ],
                fb.loc[
                    fb["Date"].le(cutoff),
                    columns,
                ],
            )

            del a, b, fa, fb
            gc.collect()

        return (
            "H7/H14/H30 fitted objects and training "
            "features unchanged after future poisoning"
        )

    check(
        "Future poisoning and fit isolation",
        future_poisoning,
    )

    def feature_perturbation():

        d = cutoff + pd.Timedelta(days=45)

        changed = sample.copy()

        mask = changed["Date"].eq(d)

        assert mask.any()

        changed.loc[
            mask, "Units_Sold"
        ] += 10000

        for h in [1, 7, 14, 30]:

            print(f"  Testing perturbation H{h}")

            pipe = fit_pipeline(sample, h)

            a, cols = pipe.transform(sample)

            history_features = [
                name for name in cols
                if REGISTRY[name].availability == "H"
            ]

            assert history_features

            for name in history_features:

                assert REGISTRY[
                    name
                ].horizon_shifted

            b, _ = pipe.transform(changed)

            protected_end = (
                d + pd.Timedelta(days=h - 1)
            )

            columns = KEYS + history_features

            compare(
                a.loc[
                    a["Date"].le(protected_end),
                    columns,
                ],
                b.loc[
                    b["Date"].le(protected_end),
                    columns,
                ],
            )

            next_date = d + pd.Timedelta(days=h)

            x = a.loc[
                a["Date"].eq(next_date),
                KEYS + ["lag_1"],
            ]

            y = b.loc[
                b["Date"].eq(next_date),
                KEYS + ["lag_1"],
            ]

            assert not x.empty

            joined = x.merge(
                y,
                on=KEYS,
                suffixes=("_original", "_changed"),
                validate="one_to_one",
            )

            assert np.isclose(
                joined["lag_1_changed"]
                - joined["lag_1_original"],
                10000,
            ).any()

            print(
                f"    {len(history_features)} "
                "history features protected"
            )

            del pipe, a, b
            gc.collect()

        return (
            "H1/H7/H14/H30 protected periods verified; "
            "positive response after allowed date"
        )

    check(
        "Feature perturbation and horizon shifts",
        feature_perturbation,
    )

    def serving_parity():

        rng = np.random.default_rng(42)

        offsets = sorted(
            rng.choice(
                np.arange(35, 100),
                size=3,
                replace=False,
            ).tolist()
        )

        comparisons = 0

        for h in [7, 14, 30]:

            print(f"  Testing serving parity H{h}")

            pipe = FeaturePipeline.load(
                MODELS_DIR
                / "pipeline_dev"
                / f"h{h}"
            )

            batch, cols = pipe.transform(sample)

            deployable = [
                name for name in cols
                if REGISTRY[name].availability
                in {"K", "H", "S"}
            ]

            assert deployable

            for offset in offsets:

                origin = (
                    cutoff
                    + pd.Timedelta(days=offset)
                )

                target_date = (
                    origin
                    + pd.Timedelta(days=h)
                )

                history = sample.loc[
                    sample["Date"].le(origin)
                ].copy()

                assert history["Date"].max() == origin

                future, _ = pipe.transform_future(
                    history
                )

                columns = KEYS + deployable

                expected = batch.loc[
                    batch["Date"].eq(target_date),
                    columns,
                ]

                actual = future.loc[
                    future["Date"].eq(target_date),
                    columns,
                ]

                assert not expected.empty
                assert len(actual) == len(expected)

                compare(
                    expected,
                    actual,
                    exact=False,
                )

                comparisons += 1

                print(
                    f"    PASS: {target_date.date()} | "
                    f"{len(deployable)} features | "
                    f"{len(actual)} series"
                )

            del pipe, batch
            gc.collect()

        return (
            f"{comparisons} serving parity comparisons "
            "passed using persisted development pipelines"
        )

    check(
        "Batch versus serving parity",
        serving_parity,
    )

    def negative_control():

        d = cutoff + pd.Timedelta(days=45)

        changed = sample.copy()

        changed.loc[
            changed["Date"].eq(d),
            "Units_Sold",
        ] += 10000

        def deliberately_leaky(frame):

            result = sorted_frame(frame)

            result["bad_feature"] = (
                result.groupby(
                    SERIES, observed=True
                )["Units_Sold"].shift(-1)
            )

            return result.loc[
                result["Date"].le(d),
                KEYS + ["bad_feature"],
            ]

        a = deliberately_leaky(sample)
        b = deliberately_leaky(changed)

        detected = False

        try:
            compare(a, b)

        except AssertionError:
            detected = True

        assert detected, (
            "Audit failed to detect intentional leakage"
        )

        return "Deliberately leaky future feature detected"

    check(
        "Deliberate leakage negative control",
        negative_control,
    )

    failed = sum(
        row["status"] == "FAIL"
        for row in RESULTS
    )

    report_path = (
        REPORTS_DIR / "leakage_stage2.json"
    )

    report_path.write_text(
        json.dumps({
            "stage": "feature_leakage",
            "sample_series": len(selected),
            "sample_rows": len(sample),
            "seed": 42,
            "checks": RESULTS,
            "passed": len(RESULTS) - failed,
            "failed": failed,
            "seconds": round(
                time.perf_counter() - started, 2
            ),
        }, indent=2),
        encoding="utf-8",
    )

    print("\n=== TASK 10.2 SUMMARY ===")

    print(
        f"Passed: {len(RESULTS) - failed}/{len(RESULTS)}"
    )

    print(f"Failed: {failed}")
    print(f"Report: {report_path}")

    if failed:
        raise SystemExit(1)

    print("\nALL TASK 10.2 CHECKS PASSED")


if __name__ == "__main__":
    main()
