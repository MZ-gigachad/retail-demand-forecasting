
"""Feature catalog and generated dataset consistency tests."""

import json
import re

import pyarrow.parquet as pq
import pytest

from src.config import PROCESSED_DIR, ROOT
from src.features.base import check_no_forbidden


def _catalog_names():

    text = (ROOT / "docs/feature_catalog.md").read_text(
        encoding="utf-8"
    )

    section = text.split(
        "## 5. Registered features", 1
    )[1].split(
        "## 6. Default model feature sets", 1
    )[0]

    return re.findall(
        r"^\| `([^`]+)` \|",
        section,
        flags=re.MULTILINE,
    )


def test_catalog_feature_inventory():
    """Validate catalog even without generated datasets."""

    names = _catalog_names()

    assert len(names) == 79
    assert len(set(names)) == 79

    check_no_forbidden(names)


@pytest.mark.parametrize("horizon", [1, 7])
def test_catalog_matches_saved_feature_frames(horizon):
    """Validate generated datasets when available."""

    path = PROCESSED_DIR / f"features_h{horizon}.parquet"

    if not path.is_file():
        pytest.skip(
            f"Generated horizon {horizon} dataset not available"
        )

    names = _catalog_names()

    schema = pq.read_schema(path)

    attrs = json.loads(
        schema.metadata[b"PANDAS_ATTRS"]
    )

    assert attrs["horizon"] == horizon
    assert set(names) == set(attrs["feature_names"])
    assert set(names).issubset(schema.names)
