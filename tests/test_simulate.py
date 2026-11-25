"""DGP forms must equal pymc_marketing 1.3.0 transformers; ground truth consistent."""
import json
import sys
from pathlib import Path

import numpy as np
import pytensor.tensor as pt
import pytensor.xtensor as ptx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.mmm import simulate as sim  # noqa: E402


def _xt(a):
    return ptx.as_xtensor(pt.as_tensor_variable(a), dims=("date",))


def test_adstock_saturation_match_pymc_marketing():
    from pymc_marketing.mmm.transformers import geometric_adstock, logistic_saturation

    x = np.random.default_rng(1).random(40)
    for alpha in (0.2, 0.7):
        ref = geometric_adstock(_xt(x), alpha=alpha, l_max=sim.L_MAX, normalize=True, dim="date").eval()
        np.testing.assert_allclose(sim.geometric_adstock_np(x, alpha), np.asarray(ref.values if hasattr(ref, "values") else ref), atol=1e-9)
    ref = logistic_saturation(_xt(x), lam=3.0).eval()
    np.testing.assert_allclose(sim.logistic_saturation_np(x, 3.0), np.asarray(ref.values if hasattr(ref, "values") else ref), atol=1e-9)


def test_ground_truth_consistent():
    df, truth = sim.simulate(0)
    shares = [v["share_of_media_contribution"] for v in truth["channels"].values()]
    assert abs(sum(shares) - 1) < 1e-9
    assert (df[sim.CHANNELS] >= 0).all().all() and (df["sales"] > 0).all()
    assert truth["target_scale_T"] == df["sales"].max()
    assert df.equals(sim.simulate(0)[0])  # deterministic
    json.dumps(truth)


def test_mmm_mean_matches_simulated_mean():
    """Build the MMM, fix all RVs to the truth with pm.do, mu*T == simulated mean."""
    import pandas as pd
    import pymc as pm
    from pymc_marketing.mmm import GeometricAdstock, LogisticSaturation
    from pymc_marketing.mmm.mmm import MMM

    df, truth = sim.simulate(0)
    mmm = MMM(date_column="date", channel_columns=sim.CHANNELS,
              adstock=GeometricAdstock(l_max=sim.L_MAX), saturation=LogisticSaturation(),
              yearly_seasonality=sim.N_FOURIER, control_columns=["price_index", "trend"],
              target_column="sales")
    X, y = df.drop(columns="sales"), df["sales"]
    mmm.build_model(X, y)
    ch = truth["channels"]
    fixed = {
        "intercept_contribution": truth["intercept"],
        "adstock_alpha": np.array([ch[c]["adstock_alpha"] for c in sim.CHANNELS]),
        "saturation_lam": np.array([ch[c]["saturation_lam"] for c in sim.CHANNELS]),
        "saturation_beta": np.array([ch[c]["saturation_beta"] for c in sim.CHANNELS]),
        "gamma_control": np.array([truth["gamma_control"][k] for k in ["price_index", "trend"]]),
        "gamma_fourier": np.array([truth["gamma_fourier"][k] for k in ["sin_1", "sin_2", "cos_1", "cos_2"]]),
        "y_sigma": truth["sigma"],
    }
    model = pm.do(mmm.model, fixed)
    mu = pm.draw(model["mu"], random_seed=0)
    T = truth["target_scale_T"]
    # independent mean from the DGP pieces
    expected = np.zeros(len(df))
    for c in sim.CHANNELS:
        x = df[c].to_numpy() / df[c].max()
        a = sim.geometric_adstock_np(x, ch[c]["adstock_alpha"])
        expected += sim.BETA_RAW[c] * sim.logistic_saturation_np(a, ch[c]["saturation_lam"])
    four = sim.fourier_terms(pd.DatetimeIndex(df["date"]))
    expected += sim.INTERCEPT_RAW + four @ np.array(sim.FOURIER_RAW["sin"] + sim.FOURIER_RAW["cos"])
    expected += sim.TREND_TOTAL_RAW * df["trend"].to_numpy() + sim.PRICE_EFFECT_RAW * df["price_index"].to_numpy()
    np.testing.assert_allclose(np.asarray(mu).ravel() * T, expected, rtol=1e-6)
