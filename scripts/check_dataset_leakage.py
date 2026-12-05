
"""Day 7 leakage and dataset consistency audit."""

import json
import time

import numpy as np
import pandas as pd

from src.config import (
    CFG,
    MODELS_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
)
from src.features.base import FORBIDDEN_COLUMNS

KEYS = ["Date", "Store_ID", "Product_ID"]
SERIES = ["Store_ID", "Product_ID"]

RESULTS = []


def check(name, function):

    started = time.perf_counter()

    try:
        detail = function()
        status = "PASS"

    except Exception as exc:
        status = "FAIL"
        detail = f"{type(exc).__name__}: {exc}"

    seconds = round(time.perf_counter() - started, 2)

    RESULTS.append({
        "check": name,
        "status": status,
        "detail": str(detail),
        "seconds": seconds,
    })

    print(f"{status}: {name} | {detail}")


def normalized_keys(df):

    result = df[KEYS].copy()

    result["Date"] = pd.to_datetime(
        result["Date"]
    ).astype("datetime64[ns]")

    for c in SERIES:
        result[c] = result[c].astype("string")

    return result.sort_values(
        KEYS
    ).reset_index(drop=True)


def assert_same_keys(a, b):

    pd.testing.assert_frame_equal(
        normalized_keys(a),
        normalized_keys(b),
        check_dtype=False,
    )


def main():

    RESULTS.clear()

    started = time.perf_counter()

    split = {
        k: pd.Timestamp(CFG["split"][k])
        for k in [
            "train_end",
            "val_start",
            "val_end",
            "test_start",
            "test_end",
        ]
    }

    common = pd.read_parquet(
        PROCESSED_DIR / "eval_index_all_models.parquet"
    )

    initial = pd.read_parquet(
        PROCESSED_DIR / "eval_index.parquet"
    )

    clean = pd.read_parquet(
        PROCESSED_DIR / "clean_sales.parquet",
        columns=KEYS + [
            "Units_Sold",
            "Units_Sold_Raw",
            "Row_Created",
            "Units_Imputed",
            "Negative_Fixed",
        ],
    )

    def chronological_split():

        assert split["train_end"] < split["val_start"]
        assert split["val_end"] < split["test_start"]

        for name in ["val", "test"]:

            dates = common.loc[
                common["split"].eq(name), "Date"
            ]

            assert not dates.empty

            assert dates.min() >= split[f"{name}_start"]
            assert dates.max() <= split[f"{name}_end"]

        assert not common.duplicated(KEYS).any()

        return "Chronological boundaries and unique keys verified"

    check("Chronological split separation", chronological_split)

    def catboost_split():

        root = PROCESSED_DIR / "catboost"

        checked = 0

        for h in [7, 14, 30]:

            for name in ["train", "val", "test"]:

                file = root / f"h{h}" / f"{name}.parquet"

                if not file.exists():

                    matches = list(
                        root.rglob(f"*{name}.parquet")
                    )

                    matches = [
                        p for p in matches
                        if (
                            p.parent.name == f"h{h}"
                            or f"h{h}_" in p.name
                        )
                        and not p.name.endswith(
                            "val_all.parquet"
                        )
                    ]

                    assert len(matches) == 1, (
                        f"Cannot locate H{h} {name}"
                    )

                    file = matches[0]

                frame = pd.read_parquet(
                    file,
                    columns=KEYS + ["split", "horizon"],
                )

                assert not frame.duplicated(KEYS).any()
                assert frame["split"].eq(name).all()
                assert frame["horizon"].eq(h).all()

                if name == "train":

                    assert (
                        frame["Date"].max()
                        <= split["train_end"]
                    )

                else:

                    assert (
                        frame["Date"].min()
                        >= split[f"{name}_start"]
                    )

                    assert (
                        frame["Date"].max()
                        <= split[f"{name}_end"]
                    )

                    origins = (
                        frame["Date"]
                        - pd.Timedelta(days=h)
                    )

                    assert origins.ge(
                        split["train_end"]
                    ).all()

                    expected = initial.loc[
                        initial["split"].eq(name)
                    ]

                    assert_same_keys(frame, expected)

                checked += 1

        return f"{checked} CatBoost datasets verified"

    check("CatBoost split and origin separation", catboost_split)

    def lstm_windows():

        root = PROCESSED_DIR / "lstm"

        meta = pd.read_parquet(
            root / "series_index.parquet"
        )

        dates = np.load(
            root / "dates.npy",
            mmap_mode="r",
        )

        manifest = json.loads(
            (root / "manifest.json").read_text(
                encoding="utf-8"
            )
        )

        global_start = pd.Timestamp(
            manifest["global_start"]
        )

        seq_len = manifest["seq_len"]
        out_len = manifest["out_len"]

        total = 0

        for name in ["train", "val", "test"]:

            samples = pd.read_parquet(
                root / f"samples_{name}.parquet"
            )

            assert not samples.duplicated([
                "series_idx", "origin_pos"
            ]).any()

            joined = samples.merge(
                meta[[
                    "series_idx",
                    "start_pos",
                    "length",
                ]],
                on="series_idx",
                how="left",
                validate="many_to_one",
            )

            assert joined["length"].notna().all()

            assert joined["origin_pos"].ge(
                seq_len - 1
            ).all()

            assert (
                joined["origin_pos"] + out_len
                < joined["length"]
            ).all()

            positions = (
                joined["start_pos"]
                + joined["origin_pos"]
            ).to_numpy(dtype=np.int64)

            origins = (
                global_start
                + pd.to_timedelta(
                    dates[positions], unit="D"
                )
            )

            assert np.array_equal(
                origins.to_numpy(dtype="datetime64[ns]"),
                joined["origin_date"].to_numpy(
                    dtype="datetime64[ns]"
                ),
            )

            first = origins + pd.Timedelta(days=1)

            last = origins + pd.Timedelta(days=out_len)

            if name == "train":

                assert (last <= split["train_end"]).all()

            else:

                assert (
                    first >= split[f"{name}_start"]
                ).all()

                assert (
                    last <= split[f"{name}_end"]
                ).all()

            total += len(samples)

        return f"{total:,} windows verified"

    check("LSTM target-window separation", lstm_windows)

    def prophet_split():

        root = PROCESSED_DIR / "prophet"

        total = 0

        for filename in [
            "levels.parquet",
            "series_selected.parquet",
        ]:

            frame = pd.read_parquet(
                root / filename
            )

            assert not frame.duplicated([
                "unique_id", "ds"
            ]).any()

            for name in ["train", "val", "test"]:

                dates = frame.loc[
                    frame["split"].eq(name), "ds"
                ]

                assert not dates.empty

                if name == "train":

                    assert dates.max() <= split["train_end"]

                else:

                    assert dates.min() >= split[f"{name}_start"]
                    assert dates.max() <= split[f"{name}_end"]

            total += len(frame)

        return f"{total:,} Prophet rows verified"

    check("Prophet split separation", prophet_split)

    def target_integrity():

        assert not clean.duplicated(KEYS).any()

        assert clean["Units_Sold"].notna().all()

        assert np.isfinite(
            clean["Units_Sold"].to_numpy()
        ).all()

        assert clean["Units_Sold"].ge(0).all()

        joined = common.merge(
            clean,
            on=KEYS,
            how="left",
            validate="one_to_one",
            indicator=True,
        )

        assert joined["_merge"].eq("both").all()

        assert joined["Units_Sold_Raw"].notna().all()
        assert joined["Units_Sold_Raw"].ge(0).all()

        flags = [
            "Row_Created",
            "Units_Imputed",
            "Negative_Fixed",
        ]

        assert joined[flags].eq(0).all().all()

        return "Valid raw targets; no repaired evaluation rows"

    check("Target integrity", target_integrity)

    def common_index():

        assert not common.duplicated(KEYS).any()

        initial_keys = pd.MultiIndex.from_frame(
            normalized_keys(initial)
        )

        common_keys = pd.MultiIndex.from_frame(
            normalized_keys(common)
        )

        assert common_keys.isin(initial_keys).all()

        for h in [7, 14, 30]:

            available = pd.read_parquet(
                PROCESSED_DIR
                / "lstm"
                / f"eval_index_h{h}.parquet"
            )

            available_keys = pd.MultiIndex.from_frame(
                normalized_keys(available)
            )

            assert common_keys.isin(
                available_keys
            ).all()

            baseline = pd.read_parquet(
                PROCESSED_DIR
                / "baselines"
                / f"h{h}.parquet"
            )

            assert_same_keys(baseline, common)

            assert baseline["horizon"].eq(h).all()

            origins = (
                baseline["Date"]
                - pd.Timedelta(days=h)
            )

            assert origins.eq(
                baseline["forecast_origin"]
            ).all()

        return f"{len(common):,} shared keys verified"

    check("Common evaluation index", common_index)

    def forbidden_features():

        forbidden = {
            str(c).casefold()
            for c in FORBIDDEN_COLUMNS
        }

        total = 0

        for h in [7, 14, 30]:

            manifest = json.loads(
                (
                    MODELS_DIR
                    / "pipeline_dev"
                    / f"h{h}"
                    / "manifest.json"
                ).read_text(encoding="utf-8")
            )

            assert pd.Timestamp(
                manifest["fit_end"]
            ) == split["train_end"]

            assert pd.Timestamp(
                manifest["fit_max_date"]
            ) <= split["train_end"]

            for name, features in (
                manifest["feature_sets"].items()
            ):

                bad = {
                    str(c).casefold()
                    for c in features
                } & forbidden

                assert not bad, f"{name}: {bad}"

                assert len(features) == len(set(features))

                total += len(features)

        return f"{total} feature-list entries checked"

    check("Forbidden feature and fit-cutoff audit", forbidden_features)

    def baseline_integrity():

        from src.evaluation.baselines import BASELINE_NAMES

        for h in [7, 14, 30]:

            frame = pd.read_parquet(
                PROCESSED_DIR
                / "baselines"
                / f"h{h}.parquet"
            )

            values = frame[
                BASELINE_NAMES
            ].to_numpy(dtype=np.float64)

            assert np.isfinite(values).all()
            assert (values >= 0).all()

            assert_same_keys(frame, common)

        return "All baseline predictions finite and nonnegative"

    check("Baseline prediction integrity", baseline_integrity)

    failed = sum(
        row["status"] == "FAIL"
        for row in RESULTS
    )

    REPORTS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    report_path = (
        REPORTS_DIR
        / "leakage_stage1.json"
    )

    report_path.write_text(
        json.dumps({
            "stage": "dataset_integrity",
            "checks": RESULTS,
            "passed": len(RESULTS) - failed,
            "failed": failed,
            "seconds": round(
                time.perf_counter() - started, 2
            ),
        }, indent=2),
        encoding="utf-8",
    )

    print("\n=== TASK 10.1 SUMMARY ===")

    print(
        f"Passed: {len(RESULTS) - failed}/{len(RESULTS)}"
    )

    print(f"Failed: {failed}")
    print(f"Report: {report_path}")

    if failed:
        raise SystemExit(1)

    print("\nALL TASK 10.1 CHECKS PASSED")


if __name__ == "__main__":
    main()
