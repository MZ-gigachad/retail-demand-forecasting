
"""Independent provenance and reproducibility checks."""

import gc
import hashlib
import json
import tempfile
import time

import numpy as np
import pandas as pd

from scripts.check_dataset_leakage import (
    RESULTS,
    assert_same_keys,
    check,
)
from src.config import (
    CFG,
    MODELS_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
)
from src.datasets.scalers import lookup_scalers
from src.features.external_features import fit_climatology
from src.features.pipeline import FeaturePipeline
from src.features.registry import REGISTRY

KEYS = ["Date", "Store_ID", "Product_ID"]
SERIES = ["Store_ID", "Product_ID"]


def independent_scalers(train):

    data = train[
        SERIES + ["Category", "Units_Sold"]
    ].copy()

    data["z"] = np.log1p(
        data["Units_Sold"].astype("float64")
    )

    global_mu = data["z"].mean()
    global_sigma = max(data["z"].std(), 0.001)

    categories = {}

    for category, group in data.groupby(
        "Category", observed=True
    ):

        categories[category] = (
            group["z"].mean(),
            max(group["z"].std(), 0.001)
            if len(group) > 1 else 0.001,
        )

    rows = []

    for keys, group in data.groupby(
        SERIES, observed=True
    ):

        category = group["Category"].iloc[0]

        values = group["z"].to_numpy()

        mu = float(np.mean(values))

        sigma = (
            float(np.std(values, ddof=1))
            if len(values) > 1 else 0.0
        )

        fallback = (
            len(values) < 60
            or sigma < 0.001
        )

        cat_mu, cat_sigma = categories[category]

        if fallback:
            mu, sigma = cat_mu, cat_sigma

        rows.append({
            "Store_ID": keys[0],
            "Product_ID": keys[1],
            "Category": category,
            "mu": mu,
            "sigma": max(sigma, 0.001),
            "n_train": len(values),
            "fallback_used": int(fallback),
            "cat_mu": cat_mu,
            "cat_sigma": cat_sigma,
            "global_mu": global_mu,
            "global_sigma": global_sigma,
        })

    return pd.DataFrame(rows)


def file_hash(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def main():

    RESULTS.clear()

    started = time.perf_counter()

    cutoff = pd.Timestamp(
        CFG["split"]["train_end"]
    )

    clean = pd.read_parquet(
        PROCESSED_DIR / "clean_sales.parquet"
    )

    train = clean.loc[
        clean["Date"].le(cutoff)
    ].copy()

    assert train["Date"].max() == cutoff

    pipe = FeaturePipeline.load(
        MODELS_DIR / "pipeline_dev" / "h7"
    )

    common = pd.read_parquet(
        PROCESSED_DIR / "eval_index_all_models.parquet"
    )

    info = {}

    def scaler_provenance():

        expected = independent_scalers(train)

        columns = expected.columns.tolist()

        expected = expected.sort_values(
            SERIES
        ).reset_index(drop=True)

        for h in [7, 14, 30]:

            fitted = FeaturePipeline.load(
                MODELS_DIR
                / "pipeline_dev"
                / f"h{h}"
            )

            actual = fitted.scalers_[
                columns
            ].sort_values(
                SERIES
            ).reset_index(drop=True)

            # Normalize identifier representations only.
            # Numerical values and tolerances remain unchanged.
            expected_compare = expected.copy()
            actual_compare = actual.copy()

            for column in SERIES + ["Category"]:

                expected_compare[column] = (
                    expected_compare[column].astype("string")
                )

                actual_compare[column] = (
                    actual_compare[column].astype("string")
                )

            pd.testing.assert_frame_equal(
                expected_compare,
                actual_compare,
                check_dtype=False,
                check_exact=False,
                rtol=1e-8,
                atol=1e-8,
            )

            assert actual["n_train"].sum() == len(train)

        return (
            f"{len(expected):,} series scalers independently "
            f"verified from {len(train):,} training rows"
        )

    check(
        "Independent scaler provenance",
        scaler_provenance,
    )

    def climatology_provenance():

        expected = fit_climatology(
            train,
            fit_end=cutoff,
        )

        for h in [7, 14, 30]:

            fitted = FeaturePipeline.load(
                MODELS_DIR
                / "pipeline_dev"
                / f"h{h}"
            )

            pd.testing.assert_frame_equal(
                expected.reset_index(drop=True),
                fitted.climatology_.reset_index(drop=True),
                check_dtype=False,
                check_exact=False,
                atol=1e-6,
                rtol=1e-6,
            )

            assert fitted.fit_max_date_ <= cutoff

        return (
            f"{len(expected):,} climatology rows "
            "recomputed from training-only observations"
        )

    check(
        "Training-only climatology provenance",
        climatology_provenance,
    )

    selected = (
        train.groupby(SERIES, observed=True)
        .size()
        .rename("n")
        .reset_index()
    )

    selected = selected.loc[
        selected["n"].ge(400)
    ].sample(
        n=12,
        random_state=42,
    )[SERIES]

    sample = clean.merge(
        selected,
        on=SERIES,
        validate="many_to_one",
    )

    def horizon_audit():

        total = 0

        for h in [7, 14, 30]:

            fitted = FeaturePipeline.load(
                MODELS_DIR
                / "pipeline_dev"
                / f"h{h}"
            )

            frame, columns = fitted.transform(sample)

            frame = frame.sort_values(
                SERIES + ["Date"]
            )

            history = [
                c for c in columns
                if REGISTRY[c].availability == "H"
            ]

            assert len(history) == 27

            for name in history:

                assert REGISTRY[name].horizon_shifted

            for k in [1, 7, 14, 21, 28]:

                expected = frame.groupby(
                    SERIES,
                    observed=True,
                )["Units_Sold"].shift(k + h - 1)

                np.testing.assert_allclose(
                    frame[f"lag_{k}"].to_numpy(
                        dtype=np.float64
                    ),
                    expected.to_numpy(
                        dtype=np.float64
                    ),
                    atol=1e-6,
                    rtol=1e-6,
                    equal_nan=True,
                )

                total += 1

            del frame
            gc.collect()

        return (
            f"{total} numerical lag checks; "
            "all history features marked horizon-shifted"
        )

    check(
        "Numeric horizon-shift audit",
        horizon_audit,
    )

    def reproducibility():

        verified = 0

        with tempfile.TemporaryDirectory() as temp:

            from pathlib import Path

            root = Path(temp)

            for h in [7, 14, 30]:

                fitted = FeaturePipeline.load(
                    MODELS_DIR
                    / "pipeline_dev"
                    / f"h{h}"
                )

                a, cols_a = fitted.transform(sample)
                b, cols_b = fitted.transform(sample)

                assert cols_a == cols_b

                columns = KEYS + cols_a

                a = a[columns].sort_values(
                    KEYS
                ).reset_index(drop=True)

                b = b[columns].sort_values(
                    KEYS
                ).reset_index(drop=True)

                pd.testing.assert_frame_equal(
                    a, b, check_exact=True
                )

                first = root / f"h{h}_a.parquet"
                second = root / f"h{h}_b.parquet"

                a.to_parquet(first, index=False)
                b.to_parquet(second, index=False)

                assert file_hash(first) == file_hash(second)

                folder_a = root / f"pipeline_h{h}_a"
                folder_b = root / f"pipeline_h{h}_b"

                fitted.save(folder_a)
                fitted.save(folder_b)

                files_a = {
                    p.name for p in folder_a.iterdir()
                    if p.is_file()
                }

                files_b = {
                    p.name for p in folder_b.iterdir()
                    if p.is_file()
                }

                assert files_a == files_b

                for name in sorted(files_a):

                    if name == "manifest.json":

                        ma = json.loads(
                            (folder_a / name).read_text(
                                encoding="utf-8"
                            )
                        )

                        mb = json.loads(
                            (folder_b / name).read_text(
                                encoding="utf-8"
                            )
                        )

                        assert ma == mb

                    else:

                        assert file_hash(
                            folder_a / name
                        ) == file_hash(
                            folder_b / name
                        ), name

                    verified += 1

                del a, b
                gc.collect()

        return (
            "Three sampled feature exports reproduced "
            f"byte-for-byte; {verified} pipeline files checked"
        )

    check(
        "Sampled artifact reproducibility",
        reproducibility,
    )

    def row_ledger():

        from src.datasets.rows import build_eval_index

        split = dict(CFG["split"])

        for key in [
            "train_end",
            "val_start",
            "val_end",
            "test_start",
            "test_end",
        ]:

            split[key] = pd.Timestamp(split[key])

        assert "min_history_for_eval" in split

        fitted = FeaturePipeline.load(
            MODELS_DIR / "pipeline_dev" / "h30"
        )

        frame, _ = fitted.transform(clean)

        index, ledger = build_eval_index(
            frame, split
        )

        assert int(
            ledger.to_numpy().sum()
        ) == len(clean)

        initial = pd.read_parquet(
            PROCESSED_DIR / "eval_index.parquet"
        )

        assert_same_keys(index, initial)

        assert not index.duplicated(KEYS).any()

        assert len(common) <= len(index)

        info["ledger"] = {
            "clean_rows": len(clean),
            "initial_eligible_rows": len(index),
            "initial_excluded_rows": len(clean) - len(index),
            "shared_rows": len(common),
            "additional_coverage_exclusions": (
                len(index) - len(common)
            ),
        }

        del frame
        gc.collect()

        return (
            f"{len(clean):,} input rows reconciled; "
            f"{len(index):,} initial evaluation rows; "
            f"{len(common):,} shared evaluation rows"
        )

    check(
        "Evaluation row ledger reconciliation",
        row_ledger,
    )

    def prophet_scope():

        root = PROCESSED_DIR / "prophet"

        metadata = pd.read_parquet(
            root / "selected_series_metadata.parquet"
        )

        selected_keys = metadata[SERIES].drop_duplicates()

        assert len(selected_keys) == 40

        shared = common.merge(
            selected_keys,
            on=SERIES,
            validate="many_to_one",
        )

        assert not shared.duplicated(KEYS).any()

        frame = pd.read_parquet(
            root / "series_selected.parquet"
        )

        if "Date" not in frame.columns:
            frame["Date"] = frame["ds"]

        available = frame.loc[
            frame["split"].isin(["val", "test"]),
            KEYS + ["split"],
        ]

        joined = shared.merge(
            available,
            on=KEYS + ["split"],
            how="left",
            validate="one_to_one",
            indicator=True,
        )

        assert joined["_merge"].eq("both").all()

        assert len(
            shared[SERIES].drop_duplicates()
        ) == 40

        shared = shared.sort_values(
            KEYS
        ).reset_index(drop=True)

        shared.to_parquet(
            root / "eval_index_selected.parquet",
            index=False,
        )

        info["prophet_scope"] = {
            "selected_series": 40,
            "shared_rows": len(shared),
            "split_counts": shared[
                "split"
            ].value_counts().to_dict(),
        }

        return (
            f"All 40 Prophet series covered; "
            f"{len(shared):,} comparable evaluation keys"
        )

    check(
        "Prophet shared evaluation scope",
        prophet_scope,
    )

    def duplicates_and_targets():

        checked = 0

        for path in sorted(
            (PROCESSED_DIR / "catboost").rglob("*.parquet")
        ):

            frame = pd.read_parquet(
                path,
                columns=KEYS + ["Units_Sold"],
            )

            assert not frame.duplicated(KEYS).any(), path

            target = frame["Units_Sold"].to_numpy(
                dtype=np.float64
            )

            assert np.isfinite(target).all(), path
            assert (target >= 0).all(), path

            checked += 1

        assert checked == 12

        return (
            f"{checked} CatBoost datasets checked "
            "for duplicate keys and invalid targets"
        )

    check(
        "All CatBoost targets and duplicate keys",
        duplicates_and_targets,
    )

    # Informational diagnostics, not model-selection criteria.

    scaler_rows = pipe.scalers_

    all_series = clean[
        SERIES + ["Category"]
    ].drop_duplicates()

    resolved = lookup_scalers(
        all_series,
        scaler_rows,
    )

    cold = all_series.merge(
        scaler_rows[SERIES],
        on=SERIES,
        how="left",
        indicator=True,
    )

    info["cold_start"] = {
        "total_series": len(all_series),
        "training_series": len(scaler_rows),
        "unseen_series": int(
            cold["_merge"].eq("left_only").sum()
        ),
        "weak_training_series": int(
            scaler_rows["fallback_used"].sum()
        ),
        "scaler_sources": resolved[
            "scaler_source"
        ].value_counts().to_dict(),
    }

    drift = []

    features = [
        "lag_1",
        "lag_7",
        "rolling_mean_28",
        "rolling_std_28",
        "promo_share_28",
        "temp_normal",
    ]

    root = PROCESSED_DIR / "catboost"

    for h in [7, 14, 30]:

        statistics = {}

        for split_name in ["train", "val", "test"]:

            path = root / f"h{h}" / f"{split_name}.parquet"

            if not path.exists():

                matches = [
                    p for p in root.rglob(
                        f"*{split_name}.parquet"
                    )
                    if (
                        p.parent.name == f"h{h}"
                        or f"h{h}_" in p.name
                    )
                ]

                assert len(matches) == 1
                path = matches[0]

            frame = pd.read_parquet(
                path, columns=features
            )

            statistics[split_name] = {
                c: {
                    "mean": float(frame[c].mean()),
                    "std": float(frame[c].std()),
                }
                for c in features
            }

            del frame

        for name in features:

            reference = statistics["train"][name]

            for split_name in ["val", "test"]:

                current = statistics[split_name][name]

                difference = (
                    current["mean"] - reference["mean"]
                )

                standardized = (
                    difference / reference["std"]
                    if reference["std"] > 0
                    else None
                )

                drift.append({
                    "horizon": h,
                    "split": split_name,
                    "feature": name,
                    "train_mean": reference["mean"],
                    "evaluation_mean": current["mean"],
                    "standardized_mean_shift": standardized,
                    "large_shift": (
                        abs(standardized) >= 1
                        if standardized is not None
                        else None
                    ),
                })

    info["drift"] = drift

    print("\n=== INFORMATIONAL DIAGNOSTICS ===")

    print(
        json.dumps(
            info["cold_start"],
            indent=2,
        )
    )

    print(
        "Large standardized mean shifts:",
        sum(row["large_shift"] is True for row in drift),
    )

    failed = sum(
        row["status"] == "FAIL"
        for row in RESULTS
    )

    report = {
        "stage": "provenance_and_reproducibility",
        "checks": RESULTS,
        "passed": len(RESULTS) - failed,
        "failed": failed,
        "informational": info,
        "seconds": round(
            time.perf_counter() - started, 2
        ),
    }

    path = REPORTS_DIR / "leakage_stage3.json"

    path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n=== TASK 10.3 SUMMARY ===")

    print(f"Passed: {len(RESULTS) - failed}/{len(RESULTS)}")
    print(f"Failed: {failed}")
    print(f"Report: {path}")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
