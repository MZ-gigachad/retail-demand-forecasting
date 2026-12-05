"""Prepare fitted development artifacts and evaluation indices."""

import argparse
import gc
import json
import time

import numpy as np
import pandas as pd

from src.config import (
    CFG,
    EXTERNAL_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
)
from src.datasets.rows import build_eval_index
from src.features.pipeline import FeaturePipeline

KEYS = ["Date", "Store_ID", "Product_ID"]
SERIES = ["Store_ID", "Product_ID"]
HORIZONS = [7, 14, 30]


def split_config():

    split = dict(CFG["split"])

    for key in [
        "train_end",
        "val_start",
        "val_end",
        "test_start",
        "test_end",
    ]:

        split[key] = pd.Timestamp(split[key])

    return split


def normalize_keys(frame):

    frame = frame.copy()

    frame["Date"] = pd.to_datetime(
        frame["Date"]
    ).astype("datetime64[ns]")

    for key in SERIES:

        frame[key] = frame[key].astype("string")

    return frame


def prepare(features_only=False):

    started = time.perf_counter()

    split = split_config()

    cutoff = split["train_end"]

    clean = pd.read_parquet(
        PROCESSED_DIR / "clean_sales.parquet"
    )

    products = pd.read_parquet(
        EXTERNAL_DIR / "product_master.parquet"
    )

    stores = pd.read_parquet(
        EXTERNAL_DIR / "store_master.parquet"
    )

    horizons = (
        [1, 7]
        if features_only
        else HORIZONS
    )

    print(f"Clean observations: {len(clean):,}")
    print(f"Development cutoff: {cutoff.date()}")

    pipeline_summaries = {}

    for h in horizons:

        print(f"\nPreparing horizon H{h}")

        pipeline = FeaturePipeline(
            CFG,
            horizon=h,
        ).fit(
            clean,
            fit_end=cutoff,
            product_master=products,
            store_master=stores,
        )

        if features_only:

            frame, columns = pipeline.transform(
                clean
            )

            output = (
                PROCESSED_DIR
                / f"features_h{h}.parquet"
            )

            frame.to_parquet(
                output,
                compression="zstd",
                index=False,
            )

            print(
                f"PASS: {output.name} | "
                f"{len(frame):,} rows | "
                f"{len(columns)} features"
            )

            del frame

        else:

            folder = (
                MODELS_DIR
                / "pipeline_dev"
                / f"h{h}"
            )

            pipeline.save(folder)

            pipeline_summaries[f"h{h}"] = {
                "horizon": h,
                "fit_end": str(cutoff.date()),
                "fit_rows": int(pipeline.fit_rows_),
                "feature_count": len(pipeline.feature_cols_),
                "artifact_path": str(
                    folder.relative_to(MODELS_DIR)
                ),
            }


            print(
                f"PASS: Saved development pipeline H{h}"
            )

            if h == max(HORIZONS):

                frame, _ = pipeline.transform(
                    clean
                )

                index, ledger = build_eval_index(
                    frame,
                    split,
                )

                assert not index.duplicated(
                    KEYS
                ).any()

                assert int(
                    ledger.to_numpy().sum()
                ) == len(clean)

                index.to_parquet(
                    PROCESSED_DIR
                    / "eval_index.parquet",
                    compression="zstd",
                    index=False,
                )

                ledger.to_csv(
                    PROCESSED_DIR
                    / "eval_row_ledger.csv"
                )

                summary = {
                    "status": "initial_common_index",
                    "fit_end": str(cutoff.date()),
                    "max_horizon": max(HORIZONS),
                    "min_history_for_eval": int(
                        split["min_history_for_eval"]
                    ),
                    "clean_rows": len(clean),
                    "evaluation_rows": len(index),
                    "split_counts": {
                        str(k): int(v)
                        for k, v in index["split"]
                        .value_counts().items()
                    },
                    "lstm_window_coverage_verified": False,
                    "prophet_scope_verified": False,
                }

                (
                    PROCESSED_DIR / "eval_index_summary.json"
                ).write_text(
                    json.dumps(summary, indent=2),
                    encoding="utf-8",
                )


                print(
                    f"PASS: Initial evaluation index | "
                    f"{len(index):,} rows"
                )

                del frame

        del pipeline

        gc.collect()

    if not features_only:
        summary = {
            "status": "development_fitted",
            "fit_end": str(cutoff.date()),
            "horizons": HORIZONS,
            "pipelines": pipeline_summaries,
            "feature_clipping_enabled": False,
            "runtime_seconds": round(
                time.perf_counter() - started, 2
            ),
        }

        (
            PROCESSED_DIR / "pipeline_dev_summary.json"
        ).write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )

    print(
        f"Preparation runtime: "
        f"{time.perf_counter() - started:.2f} seconds"
    )


def finalize():

    root = PROCESSED_DIR / "lstm"

    initial = normalize_keys(
        pd.read_parquet(
            PROCESSED_DIR / "eval_index.parquet"
        )
    )

    series = pd.read_parquet(
        root / "series_index.parquet",
        columns=["series_idx"] + SERIES,
    )

    shared = initial.copy()

    coverage = {}

    for h in HORIZONS:

        frames = []

        for split in ["val", "test"]:

            samples = pd.read_parquet(
                root / f"samples_{split}.parquet"
            )

            frame = samples.merge(
                series,
                on="series_idx",
                validate="many_to_one",
            )

            frame["Date"] = (
                pd.to_datetime(frame["origin_date"])
                + pd.Timedelta(days=h)
            )

            frame["split"] = split

            frames.append(
                frame[KEYS + ["split"]]
            )

        candidates = normalize_keys(
            pd.concat(
                frames,
                ignore_index=True,
            )
        )

        assert not candidates.duplicated(
            KEYS
        ).any()

        eligible = initial.merge(
            candidates,
            on=KEYS + ["split"],
            how="inner",
            validate="one_to_one",
        )

        eligible = eligible.sort_values(
            KEYS
        ).reset_index(drop=True)

        eligible.to_parquet(
            root / f"eval_index_h{h}.parquet",
            compression="zstd",
            index=False,
        )

        coverage[f"h{h}"] = (
            eligible["split"]
            .value_counts()
            .to_dict()
        )

        shared = shared.merge(
            eligible,
            on=KEYS + ["split"],
            how="inner",
            validate="one_to_one",
        )

    shared = shared.sort_values(
        KEYS
    ).reset_index(drop=True)

    assert not shared.empty

    assert not shared.duplicated(
        KEYS
    ).any()

    shared.to_parquet(
        PROCESSED_DIR
        / "eval_index_all_models.parquet",
        compression="zstd",
        index=False,
    )

    report = {
        "original_eval_rows": len(initial),
        "horizon_coverage": coverage,
        "shared_all_horizons_rows": len(shared),
        "shared_counts": (
            shared["split"]
            .value_counts()
            .to_dict()
        ),
        "original_index_preserved": True,
        "prophet_comparison_requires_selected_series": True,
    }

    (root / "evaluation_coverage.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    manifest_path = root / "manifest.json"

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    from src.datasets.lstm_generator import (
        LSTMBatchGenerator,
    )

    for split in ["train", "val", "test"]:

        generator = LSTMBatchGenerator(
            root,
            split=split,
            batch_size=64,
            shuffle=False,
        )

        inputs, targets = generator[0]

        assert inputs["history"].shape[1:] == (
            56, 7
        )

        assert inputs["future"].shape[1:] == (
            30, 6
        )

        assert inputs["static"].shape[1:] == (
            4,
        )

        assert targets.shape[1:] == (
            30,
        )

        assert len(generator) > 0

        for batch_index in [0, len(generator) - 1]:
            batch_inputs, batch_targets = generator[batch_index]

            for name, values in batch_inputs.items():
                assert np.isfinite(values).all(), name

            assert np.isfinite(batch_targets).all()

            assert batch_inputs["history"].shape[1:] == (56, 7)
            assert batch_inputs["future"].shape[1:] == (30, 6)
            assert batch_inputs["static"].shape[1:] == (4,)
            assert batch_targets.shape[1:] == (30,)

            assert len(batch_targets) == len(
                batch_inputs["history"]
            )

        del generator

    manifest.update({
        "streaming_generator_verified": True,
        "evaluation_index_finalized": True,
        "comparison_index": (
            "eval_index_all_models.parquet"
        ),
    })

    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print(
        f"PASS: Shared evaluation index | "
        f"{len(shared):,} rows"
    )

    print(
        "PASS: LSTM batch shapes verified"
    )


def main():

    parser = argparse.ArgumentParser()

    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        "--features-only",
        action="store_true",
    )

    group.add_argument(
        "--finalize-only",
        action="store_true",
    )

    args = parser.parse_args()

    if args.finalize_only:

        finalize()

    else:

        prepare(
            features_only=args.features_only
        )


if __name__ == "__main__":
    main()
