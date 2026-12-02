
from pathlib import Path
import json
import re

import pyarrow.parquet as pq

from src.config import ROOT, PROCESSED_DIR
from src.features.base import check_no_forbidden


def test_catalog_matches_saved_feature_frames():

    text = (ROOT / "docs/feature_catalog.md").read_text(
        encoding="utf-8"
    )

    section = text.split(
        "## 5. Registered features", 1
    )[1].split(
        "## 6. Default model feature sets", 1
    )[0]

    names = re.findall(
        r"^\| `([^`]+)` \|",
        section,
        flags=re.MULTILINE,
    )

    assert len(names) == 79
    assert len(set(names)) == 79

    check_no_forbidden(names)

    for horizon in [1, 7]:

        schema = pq.read_schema(
            PROCESSED_DIR / f"features_h{horizon}.parquet"
        )

        attrs = json.loads(
            schema.metadata[b"PANDAS_ATTRS"]
        )

        assert attrs["horizon"] == horizon
        assert set(names) == set(attrs["feature_names"])
        assert set(names).issubset(schema.names)
