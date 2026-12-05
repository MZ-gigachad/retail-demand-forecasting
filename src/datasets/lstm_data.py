
"""Memory-efficient LSTM series store and sample indexes."""

import gc
import json
import time

import numpy as np
import pandas as pd

from src.config import CFG, MODELS_DIR, PROCESSED_DIR
from src.datasets.scalers import scale, unscale
from src.features.pipeline import FeaturePipeline

KEYS = ["Store_ID", "Product_ID"]

SEQ_LEN = 56
OUT_LEN = 30

COV = [
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "holiday",
    "festival_window",
]

STATIC = [
    "store_id",
    "product_id",
    "category",
    "department",
]


def build_sample_index(dates, valid, split_cfg):

    dates = pd.DatetimeIndex(dates)

    origins = np.arange(
        SEQ_LEN - 1,
        len(dates) - OUT_LEN,
        dtype=np.int32,
    )

    first = dates[origins + 1]
    last = dates[origins + OUT_LEN]

    train_end = pd.Timestamp(split_cfg["train_end"])
    val_start = pd.Timestamp(split_cfg["val_start"])
    val_end = pd.Timestamp(split_cfg["val_end"])
    test_start = pd.Timestamp(split_cfg["test_start"])
    test_end = pd.Timestamp(split_cfg["test_end"])

    invalid_prefix = np.concatenate(
        [[0], np.cumsum(~valid, dtype=np.int64)]
    )

    valid_targets = (
        invalid_prefix[origins + OUT_LEN + 1]
        - invalid_prefix[origins + 1]
    ) == 0

    train = origins[last <= train_end][::7]

    val = origins[
        (first >= val_start)
        & (last <= val_end)
        & valid_targets
    ]

    test = origins[
        (first >= test_start)
        & (last <= test_end)
        & valid_targets
    ]

    return {
        "train": train,
        "val": val,
        "test": test,
    }


def main():

    started = time.perf_counter()

    s = CFG["split"]

    root = PROCESSED_DIR / "lstm"
    root.mkdir(parents=True, exist_ok=True)

    print("=== LOAD DATA AND PIPELINE ===", flush=True)

    df = pd.read_parquet(
        PROCESSED_DIR / "clean_sales.parquet"
    )

    pipe = FeaturePipeline.load(
        MODELS_DIR / "pipeline_dev" / "h30"
    )

    assert pipe.fit_end == pd.Timestamp(s["train_end"])

    print("=== BUILD CALENDAR FEATURES ===", flush=True)

    frame, cols = pipe.transform(df)

    assert len(frame) == len(df)

    del df
    gc.collect()

    keep = KEYS + [
        "Date",
        "Category",
        "Units_Sold",
        "Units_Sold_Raw",
        "Row_Created",
        "Units_Imputed",
        "Negative_Fixed",
    ] + COV + STATIC

    frame = (
        frame[keep]
        .sort_values(KEYS + ["Date"])
        .reset_index(drop=True)
    )

    gc.collect()

    assert not frame.duplicated(
        KEYS + ["Date"]
    ).any()

    assert frame[COV].notna().all().all()

    assert frame["Units_Sold"].ge(0).all()

    query = frame[
        KEYS + ["Category"]
    ].drop_duplicates()

    scalers = pipe.get_scalers(query)

    assert len(scalers) == len(query)

    frame = frame.merge(
        scalers[
            KEYS + [
                "Category", "mu", "sigma",
                "scaler_source",
            ]
        ],
        on=KEYS + ["Category"],
        how="left",
        validate="many_to_one",
        sort=False,
    )

    assert frame["mu"].notna().all()
    assert frame["sigma"].ge(0.001).all()

    frame = frame.sort_values(
        KEYS + ["Date"]
    ).reset_index(drop=True)

    global_start = frame["Date"].min()

    print("\n=== CREATE MEMORY-MAPPED ARRAYS ===", flush=True)

    values = np.lib.format.open_memmap(
        root / "series_values.npy",
        mode="w+",
        dtype="float32",
        shape=(len(frame), 1 + len(COV)),
    )

    dates_array = np.lib.format.open_memmap(
        root / "dates.npy",
        mode="w+",
        dtype="int32",
        shape=(len(frame),),
    )

    metadata = []

    samples = {
        "train": [],
        "val": [],
        "test": [],
    }

    start_pos = 0

    grouped = frame.groupby(
        KEYS,
        observed=True,
        sort=False,
    )

    for series_idx, (key, g) in enumerate(grouped):

        length = len(g)
        end_pos = start_pos + length

        dates = pd.DatetimeIndex(g["Date"])

        assert dates.is_monotonic_increasing

        assert (
            dates[1:] - dates[:-1]
        ).days.tolist() == [1] * (length - 1)

        mu = float(g["mu"].iloc[0])
        sigma = float(g["sigma"].iloc[0])

        z = scale(
            g["Units_Sold"].to_numpy(),
            mu,
            sigma,
        ).astype("float32")

        assert np.isfinite(z).all()

        values[start_pos:end_pos, 0] = z

        values[start_pos:end_pos, 1:] = (
            g[COV].to_numpy(dtype="float32")
        )

        dates_array[start_pos:end_pos] = (
            dates - global_start
        ).days.to_numpy(dtype="int32")

        row = {
            "series_idx": series_idx,
            "Store_ID": str(key[0]),
            "Product_ID": str(key[1]),
            "Category": str(g["Category"].iloc[0]),
            "start_pos": start_pos,
            "length": length,
            "mu": mu,
            "sigma": sigma,
            "scaler_source": str(
                g["scaler_source"].iloc[0]
            ),
        }

        for column, code_name in [
            ("store_id", "store_code"),
            ("product_id", "product_code"),
            ("category", "category_code"),
            ("department", "department_code"),
        ]:

            row[code_name] = int(
                pipe.encode_category(
                    column,
                    [g[column].iloc[0]],
                ).iloc[0]
            )

        metadata.append(row)

        valid = (
            g[
                [
                    "Row_Created",
                    "Units_Imputed",
                    "Negative_Fixed",
                ]
            ].eq(0).all(axis=1)
            & g["Units_Sold_Raw"].notna()
            & g["Units_Sold_Raw"].ge(0)
        ).to_numpy(dtype=bool)

        positions = build_sample_index(
            dates,
            valid,
            s,
        )

        for name, origins in positions.items():

            if len(origins) == 0:
                continue

            samples[name].append(
                pd.DataFrame({
                    "series_idx": np.int32(series_idx),
                    "origin_pos": origins,
                    "origin_date": dates[origins],
                })
            )

        start_pos = end_pos

    values.flush()
    dates_array.flush()

    assert start_pos == len(frame)

    del values, dates_array

    index = pd.DataFrame(metadata)

    assert len(index) == 1080

    assert index["length"].sum() == len(frame)

    index.to_parquet(
        root / "series_index.parquet",
        index=False,
        compression="zstd",
    )

    print("PASS: Series store generated")
    print("Series:", len(index))
    print("Stored rows:", len(frame))

    print("\n=== SAVE SAMPLE INDEXES ===")

    sample_counts = {}

    for name, parts in samples.items():

        table = pd.concat(
            parts,
            ignore_index=True,
        )

        assert not table.duplicated(
            ["series_idx", "origin_pos"]
        ).any()

        assert table["origin_pos"].ge(
            SEQ_LEN - 1
        ).all()

        first = (
            table["origin_date"]
            + pd.Timedelta(days=1)
        )

        last = (
            table["origin_date"]
            + pd.Timedelta(days=OUT_LEN)
        )

        if name == "train":

            assert last.le(
                pd.Timestamp(s["train_end"])
            ).all()

        elif name == "val":

            assert first.ge(
                pd.Timestamp(s["val_start"])
            ).all()

            assert last.le(
                pd.Timestamp(s["val_end"])
            ).all()

        else:

            assert first.ge(
                pd.Timestamp(s["test_start"])
            ).all()

            assert last.le(
                pd.Timestamp(s["test_end"])
            ).all()

        table.to_parquet(
            root / f"samples_{name}.parquet",
            index=False,
            compression="zstd",
        )

        sample_counts[name] = len(table)

        print(
            f"PASS: {name}: {len(table):,} windows"
        )

    (root / "covariate_names.json").write_text(
        json.dumps(COV, indent=2),
        encoding="utf-8",
    )

    print("\n=== VERIFY MEMORY-MAPPED STORE ===")

    values = np.load(
        root / "series_values.npy",
        mmap_mode="r",
    )

    dates_array = np.load(
        root / "dates.npy",
        mmap_mode="r",
    )

    assert values.shape == (
        len(frame),
        1 + len(COV),
    )

    assert values.dtype == np.float32
    assert dates_array.dtype == np.int32

    assert np.isfinite(values).all()

    train_samples = pd.read_parquet(
        root / "samples_train.parquet"
    )

    sample = train_samples.iloc[0]

    row = index.iloc[int(sample["series_idx"])]

    origin = int(
        row["start_pos"] + sample["origin_pos"]
    )

    history = values[
        origin - SEQ_LEN + 1:origin + 1
    ]

    future_cov = values[
        origin + 1:origin + OUT_LEN + 1,
        1:,
    ]

    target = values[
        origin + 1:origin + OUT_LEN + 1,
        0,
    ]

    assert history.shape == (56, 7)
    assert future_cov.shape == (30, 6)
    assert target.shape == (30,)

    restored = unscale(
        target,
        row["mu"],
        row["sigma"],
    )

    expected = frame.iloc[
        origin + 1:origin + OUT_LEN + 1
    ]["Units_Sold"].to_numpy()

    np.testing.assert_allclose(
        restored,
        expected,
        rtol=1e-5,
        atol=1e-5,
    )

    print("PASS: History input shape:", history.shape)
    print("PASS: Future input shape:", future_cov.shape)
    print("PASS: Target shape:", target.shape)
    print("PASS: Target inverse scaling")

    manifest = {
        "fit_end": pipe.fit_end.date().isoformat(),
        "global_start": global_start.date().isoformat(),
        "series": len(index),
        "stored_rows": len(frame),
        "seq_len": SEQ_LEN,
        "out_len": OUT_LEN,
        "history_features": ["scaled_target"] + COV,
        "future_features": COV,
        "static_features": [
            "store_code",
            "product_code",
            "category_code",
            "department_code",
        ],
        "train_stride": 7,
        "eval_stride": 1,
        "sample_counts": sample_counts,
        "planned_features_included": False,
        "full_target_window_inside_split": True,
        "evaluation_index_finalized": False,
        "seconds": round(
            time.perf_counter() - started, 2
        ),
    }

    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\n=== LSTM STORE SUMMARY ===")
    print(json.dumps(manifest, indent=2))

    print("\nALL TASK 8.1 CHECKS PASSED")


if __name__ == "__main__":
    main()
