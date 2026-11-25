"""Smoke test: all pinned libs import and a tiny pymc-marketing MMM fits end to end."""
import importlib

import numpy as np
import pandas as pd
import pytest

LIBS = ["pymc", "pymc_marketing", "arviz", "numpy", "pandas", "scipy", "matplotlib",
        "plotly", "streamlit", "torch", "optuna", "pytest"]


@pytest.mark.parametrize("lib", LIBS)
def test_import(lib):
    importlib.import_module(lib)


def _tiny_data(n=60, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-03", periods=n, freq="W-MON")
    df = pd.DataFrame({"date": dates,
                       "c1": rng.gamma(4, 50, n), "c2": rng.gamma(4, 30, n)})
    y = 100 + 0.3 * df["c1"] + 0.2 * df["c2"] + rng.normal(0, 5, n)
    return df, y


def test_tiny_mmm_fits():
    from pymc_marketing.mmm import GeometricAdstock, LogisticSaturation
    from pymc_marketing.mmm.mmm import MMM

    X, y = _tiny_data()
    mmm = MMM(date_column="date", channel_columns=["c1", "c2"],
              adstock=GeometricAdstock(l_max=4), saturation=LogisticSaturation(),
              yearly_seasonality=1)
    idata = mmm.fit(X, y, draws=50, tune=50, chains=2, random_seed=42,
                    progressbar=False)
    post = idata["posterior"]
    for var in ["adstock_alpha", "saturation_lam", "saturation_beta"]:
        assert var in post.data_vars, var
    assert post["saturation_beta"].sizes["draw"] == 50
    assert np.isfinite(post["saturation_beta"].values).all()
