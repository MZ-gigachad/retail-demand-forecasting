
import numpy as np
import pandas as pd
import pytest

from src.datasets.scalers import (
    fit_series_scalers,
    lookup_scalers,
    scale,
    unscale,
)


@pytest.fixture
def training_data():

    frames = []

    for product, values in [
        ("P1", np.arange(100)),
        ("P2", np.zeros(100)),
        ("P3", np.arange(10)),
    ]:

        frames.append(pd.DataFrame({
            "Store_ID": "S1",
            "Product_ID": product,
            "Category": "Grocery",
            "Units_Sold": values,
        }))

    return pd.concat(frames, ignore_index=True)


def test_normal_series(training_data):

    table = fit_series_scalers(training_data)
    row = table.set_index("Product_ID").loc["P1"]

    expected = np.log1p(np.arange(100))

    assert row["fallback_used"] == 0
    assert row["mu"] == pytest.approx(expected.mean())
    assert row["sigma"] == pytest.approx(expected.std(ddof=1))


def test_constant_series(training_data):

    table = fit_series_scalers(training_data)
    row = table.set_index("Product_ID").loc["P2"]

    assert row["fallback_used"] == 1
    assert row["mu"] == row["cat_mu"]


def test_short_series(training_data):

    table = fit_series_scalers(training_data)
    row = table.set_index("Product_ID").loc["P3"]

    assert row["fallback_used"] == 1
    assert row["n_train"] == 10


def test_sigma_floor(training_data):

    training_data["Units_Sold"] = 0

    table = fit_series_scalers(training_data)

    assert table["sigma"].ge(0.001).all()


def test_cold_start(training_data):

    table = fit_series_scalers(training_data)

    query = pd.DataFrame({
        "Store_ID": ["S1", "S2", "S3"],
        "Product_ID": ["P1", "P4", "P5"],
        "Category": ["Grocery", "Grocery", "Unknown"],
    })

    result = lookup_scalers(query, table)

    assert result["scaler_source"].tolist() == [
        "series", "category", "global"
    ]

    assert np.isfinite(
        result[["mu", "sigma"]].to_numpy()
    ).all()


def test_round_trip():

    y = np.array([0, 1, 5, 10, 100])

    np.testing.assert_allclose(
        unscale(scale(y, 1.5, 0.8), 1.5, 0.8),
        y,
        atol=1e-8,
    )


def test_negative_target_rejected(training_data):

    training_data.loc[0, "Units_Sold"] = -1

    with pytest.raises(ValueError):
        fit_series_scalers(training_data)


def test_empty_training_rejected(training_data):

    with pytest.raises(ValueError):
        fit_series_scalers(training_data.iloc[:0])
