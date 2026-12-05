
"""Build leakage-aware CatBoost development datasets."""

import gc
import json
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import CFG, MODELS_DIR, PROCESSED_DIR
from src.datasets.rows import KEYS, train_mask
from src.datasets.split import assign_split
from src.features.base import check_no_forbidden
from src.features.model_features import CATEGORICAL_FEATURES
from src.features.pipeline import FeaturePipeline


def build_catboost_datasets(df, h, s, out_dir):

    started = time.perf_counter()

    out_dir = PROCESSED_DIR / "catboost" if out_dir is None else out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    pipe = FeaturePipeline.load(
        MODELS_DIR / "pipeline_dev" / f"h{h}"
    )

    assert pipe.h == h
    assert pipe.fit_end == pd.Timestamp(s["train_end"])

    print(f"Transforming H{h}...", flush=True)

    frame, cols = pipe.transform(df)

    assert len(frame) == len(df)
    assert len(cols) == 79

    full = list(pipe.feature_sets_["catboost_full"])
    lean = list(pipe.feature_sets_["catboost_lean"])

    assert len(full) == 67
    assert len(lean) == 25
    assert set(lean).issubset(full)

    variants = {
        "features_catboost_full": full,
        "features_catboost_lean": lean,
        "features_catboost_full_no_trend": full,
        "features_catboost_lean_no_trend": lean,
        "features_catboost_full_with_trend": list(
            dict.fromkeys(full + ["year", "trend_index"])
        ),
        "features_catboost_lean_with_trend": list(
            dict.fromkeys(lean + ["year", "trend_index"])
        ),
    }

    feature_cols = variants[
        "features_catboost_full_with_trend"
    ]

    for name, features in variants.items():

        check_no_forbidden(features)

        assert set(features).issubset(frame.columns)
        assert len(features) == len(set(features))

        (out_dir / f"{name}.json").write_text(
            json.dumps(features, indent=2),
            encoding="utf-8",
        )

    cats = [
        c for c in CATEGORICAL_FEATURES
        if c in feature_cols
    ]

    (out_dir / "cat_features.json").write_text(
        json.dumps(cats, indent=2),
        encoding="utf-8",
    )

    for c in cats:

        frame[c] = (
            frame[c].astype("string")
            .fillna("__MISSING__")
        )

    frame["split"] = assign_split(frame["Date"], s)

    eval_index = pd.read_parquet(
        PROCESSED_DIR / "eval_index.parquet"
    )

    eval_keys = pd.MultiIndex.from_frame(
        eval_index[KEYS]
    )

    frame_keys = pd.MultiIndex.from_frame(
        frame[KEYS]
    )

    assert eval_keys.is_unique
    assert frame_keys.is_unique

    frame["in_eval"] = frame_keys.isin(eval_keys)

    assert int(frame["in_eval"].sum()) == len(eval_index)

    del frame_keys, eval_keys

    frame["y_raw"] = frame["Units_Sold_Raw"]
    frame["horizon"] = np.int16(h)

    train_ok = train_mask(frame, s, h)

    val_ok = (
        frame["split"].eq("val")
        & frame["in_eval"]
    )

    test_ok = (
        frame["split"].eq("test")
        & frame["in_eval"]
    )

    val_all_ok = (
        frame["split"].eq("val")
        & frame["series_age_days"].ge(28 + h - 1)
        & frame["Units_Sold"].notna()
        & frame["Units_Sold"].ge(0)
        & (
            frame["Date"] - pd.Timedelta(days=h)
        ).ge(pd.Timestamp(s["train_end"]))
    )

    keep_cols = KEYS + [
        "Units_Sold",
        "y_raw",
        "split",
        "in_eval",
        "horizon",
    ] + feature_cols

    assert len(keep_cols) == len(set(keep_cols))

    numeric = [
        c for c in feature_cols
        if c not in cats
    ]

    assert not np.isinf(
        frame[numeric].to_numpy(dtype="float64")
    ).any()

    folder = out_dir / f"h{h}"
    folder.mkdir(parents=True, exist_ok=True)

    results = {}

    for name, mask in [
        ("train", train_ok),
        ("val", val_ok),
        ("test", test_ok),
        ("val_all", val_all_ok),
    ]:

        print(f"Writing H{h}/{name}...", flush=True)

        part = frame.loc[mask, keep_cols].copy()

        assert not part.empty
        assert not part.duplicated(KEYS).any()
        assert part["Units_Sold"].notna().all()
        assert part["Units_Sold"].ge(0).all()
        assert part[cats].notna().all().all()

        if name == "train":

            assert part["split"].eq("train").all()
            assert not part["in_eval"].any()

            assert part["Date"].max() <= pd.Timestamp(
                s["train_end"]
            )

        else:

            assert (
                part["Date"] - pd.Timedelta(days=h)
            ).ge(pd.Timestamp(s["train_end"])).all()

        if name in ("val", "test"):

            assert part["in_eval"].all()
            assert part["split"].eq(name).all()
            assert part["y_raw"].notna().all()
            assert part["y_raw"].ge(0).all()

            expected = (
                eval_index.loc[
                    eval_index["split"].eq(name),
                    KEYS,
                ]
                .sort_values(KEYS)
                .reset_index(drop=True)
            )

            actual = (
                part[KEYS]
                .sort_values(KEYS)
                .reset_index(drop=True)
            )

            for c in ["Store_ID", "Product_ID"]:

                expected[c] = expected[c].astype("string")
                actual[c] = actual[c].astype("string")

            pd.testing.assert_frame_equal(
                actual,
                expected,
                check_exact=True,
            )

            del expected, actual

        output = folder / f"{name}.parquet"
        temporary = folder / f"{name}.tmp.parquet"

        try:

            part.to_parquet(
                temporary,
                index=False,
                compression="zstd",
            )

            metadata = pq.ParquetFile(
                temporary
            ).metadata

            assert metadata.num_rows == len(part)
            assert metadata.num_columns == len(keep_cols)

            temporary.replace(output)

        finally:

            temporary.unlink(missing_ok=True)

        results[name] = {
            "rows": len(part),
            "columns": len(part.columns),
            "date_min": str(part["Date"].min().date()),
            "date_max": str(part["Date"].max().date()),
            "zero_target_pct": round(
                100 * part["Units_Sold"].eq(0).mean(),
                4,
            ),
            "size_mb": round(
                output.stat().st_size / 1024**2,
                3,
            ),
        }

        print(
            f"PASS: H{h}/{name}: {len(part):,} rows"
        )

        del part
        gc.collect()

    summary = {
        "horizon": h,
        "fit_end": pipe.fit_end.date().isoformat(),
        "full_features": len(full),
        "lean_features": len(lean),
        "categorical_features": cats,
        "datasets": results,
        "planned_features_included": False,
        "resampling": False,
        "weighting": False,
        "seconds": round(
            time.perf_counter() - started, 2
        ),
    }

    del frame, pipe
    gc.collect()

    return summary


def main():

    started = time.perf_counter()

    print("=== LOAD CLEAN DATA ===", flush=True)

    df = pd.read_parquet(
        PROCESSED_DIR / "clean_sales.parquet"
    )

    assert len(df) == 1669875

    root = PROCESSED_DIR / "catboost"

    summaries = []

    for h in [7, 14, 30]:

        print(
            f"\n=== CATBOOST HORIZON {h} ===",
            flush=True,
        )

        result = build_catboost_datasets(
            df,
            h,
            CFG["split"],
            root,
        )

        summaries.append(result)

    expected_train = {
        7: 1236991,
        14: 1229459,
        30: 1212299,
    }

    for item in summaries:

        h = item["horizon"]
        datasets = item["datasets"]

        assert datasets["train"]["rows"] == expected_train[h]
        assert datasets["val"]["rows"] == 97905
        assert datasets["test"]["rows"] == 259187

    manifest = {
        "status": "development_datasets",
        "evaluation_index": "eval_index.parquet",
        "evaluation_index_finalized": False,
        "training_target": "Units_Sold",
        "evaluation_target": "y_raw",
        "pipelines": summaries,
        "total_seconds": round(
            time.perf_counter() - started, 2
        ),
    }

    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\n=== FINAL CATBOOST SUMMARY ===")

    for item in summaries:

        print(f"\nHorizon {item['horizon']}")

        print(
            pd.DataFrame(
                item["datasets"]
            ).T.to_string()
        )

    print("\nPASS: Identical evaluation keys across horizons")
    print("PASS: Training row counts verified")
    print("PASS: Feature lists saved")
    print("PASS: No resampling or weighting")
    print("PASS: All 12 Parquet datasets generated")

    print(
        "Total seconds:",
        manifest["total_seconds"],
    )

    print("\nALL TASK 6 DATASET CHECKS PASSED")


if __name__ == "__main__":
    main()
