
"""Lazy batch reader for memory-mapped LSTM datasets."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


class LSTMBatchGenerator:

    def __init__(
        self,
        root,
        split="train",
        batch_size=64,
        shuffle=False,
        seed=42,
    ):

        if split not in ("train", "val", "test"):
            raise ValueError("Invalid split")

        if batch_size < 1:
            raise ValueError("Invalid batch size")

        self.root = Path(root)

        self.manifest = json.loads(
            (self.root / "manifest.json").read_text(
                encoding="utf-8"
            )
        )

        self.seq_len = self.manifest["seq_len"]
        self.out_len = self.manifest["out_len"]

        self.values = np.load(
            self.root / "series_values.npy",
            mmap_mode="r",
        )

        self.series = pd.read_parquet(
            self.root / "series_index.parquet"
        ).set_index("series_idx")

        self.samples = pd.read_parquet(
            self.root / f"samples_{split}.parquet"
        )

        self.batch_size = batch_size
        self.shuffle = shuffle

        self.rng = np.random.default_rng(seed)

        self.order = np.arange(len(self.samples))

        self.static_cols = [
            "store_code",
            "product_code",
            "category_code",
            "department_code",
        ]

        self.on_epoch_end()

    def __len__(self):

        return (
            len(self.samples) + self.batch_size - 1
        ) // self.batch_size

    def __getitem__(self, batch_idx):

        if batch_idx < 0 or batch_idx >= len(self):
            raise IndexError("Invalid batch index")

        positions = self.order[
            batch_idx * self.batch_size:
            (batch_idx + 1) * self.batch_size
        ]

        batch = self.samples.iloc[positions]

        n = len(batch)
        features = self.values.shape[1]

        history = np.empty(
            (n, self.seq_len, features),
            dtype=np.float32,
        )

        future = np.empty(
            (n, self.out_len, features - 1),
            dtype=np.float32,
        )

        target = np.empty(
            (n, self.out_len),
            dtype=np.float32,
        )

        static = np.empty(
            (n, 4),
            dtype=np.int32,
        )

        for i, sample in enumerate(
            batch.itertuples(index=False)
        ):

            row = self.series.loc[sample.series_idx]

            local = int(sample.origin_pos)

            if (
                local < self.seq_len - 1
                or local + self.out_len >= row["length"]
            ):
                raise ValueError("Window crosses series boundary")

            origin = int(row["start_pos"]) + local

            history[i] = self.values[
                origin - self.seq_len + 1:
                origin + 1
            ]

            future[i] = self.values[
                origin + 1:
                origin + self.out_len + 1,
                1:
            ]

            target[i] = self.values[
                origin + 1:
                origin + self.out_len + 1,
                0
            ]

            static[i] = row[
                self.static_cols
            ].to_numpy(dtype=np.int32)

        inputs = {
            "history": history,
            "future": future,
            "static": static,
        }

        return inputs, target

    def on_epoch_end(self):

        if self.shuffle:
            self.rng.shuffle(self.order)
