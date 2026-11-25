"""Fast checks: fit.py builds the model; evaluate.py recovery logic on a tiny fake posterior."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.mmm import evaluate as ev  # noqa: E402
from src.mmm import fit  # noqa: E402


def test_fit_builds_model():
    df = pd.read_csv(fit.ROOT / "data" / "synthetic_mmm.csv", parse_dates=["date"])
    mmm = fit.build_mmm()
    mmm.build_model(df.drop(columns="sales"), df["sales"])
    names = {v.name for v in mmm.model.free_RVs}
    assert {"adstock_alpha", "saturation_lam", "saturation_beta", "gamma_control",
            "gamma_fourier", "intercept_contribution", "y_sigma"} <= names


def test_hdi_and_recovery_row():
    rng = np.random.default_rng(0)
    draws = rng.normal(2.0, 0.1, 20000)
    r = ev.recovery_row(draws, 2.05)
    assert r["true_in_hdi"] and abs(r["post_mean"] - 2.0) < 0.01
    assert abs(r["abs_error"] - 0.05) < 0.01 and abs(r["rel_error"] - 0.025) < 0.005
    assert abs((r["hdi94_high"] - r["hdi94_low"]) - 2 * 1.881 * 0.1) < 0.02
    assert not ev.recovery_row(draws, 2.5)["true_in_hdi"]


def test_share_recovery_fake_posterior():
    rng = np.random.default_rng(1)
    ch, d, n = ["a", "b"], 5, 400
    base = np.stack([np.full(d, 3.0), np.full(d, 1.0)], axis=1)         # shares 0.75 / 0.25
    cc = base[None, None] + 0.01 * rng.standard_normal((2, n // 2, d, 2))
    da = xr.DataArray(cc, dims=("chain", "draw", "date", "channel"), coords={"channel": ch})
    truth = {"a": {"share_of_media_contribution": 0.75, "total_contribution": 30.0},
             "b": {"share_of_media_contribution": 0.25, "total_contribution": 10.0}}
    out = ev.share_recovery(da, T=2.0, truth_channels=truth)
    assert abs(out["a"]["share_of_media"]["post_mean"] - 0.75) < 0.01
    assert out["a"]["share_of_media"]["true_in_hdi"] and out["b"]["share_of_media"]["true_in_hdi"]
    assert abs(out["a"]["total_contribution"]["post_mean"] - 30.0) < 0.1   # 5 weeks * 3 * T=2


def test_ppc_coverage():
    rng = np.random.default_rng(2)
    d, n = 200, 400
    post = xr.Dataset({"mu": (("chain", "draw", "date"), np.full((2, n // 2, d), 0.5)),
                       "y_sigma": (("chain", "draw"), np.full((2, n // 2), 0.1))})
    idata = xr.DataTree.from_dict({"posterior": post})
    y = (0.5 + 0.1 * rng.standard_normal(d)) * 100
    p = ev.ppc(idata, y, T=100.0)
    assert 0.88 < p["coverage_94"] <= 1.0 and p["n_obs"] == d and p["in_sample"]


def _fake_idata(divergent: bool, bad_chain: bool = False):
    rng = np.random.default_rng(3)
    c, n = 4, 500
    shapes = {"intercept_contribution": (), "adstock_alpha": (4,), "saturation_lam": (4,),
              "saturation_beta": (4,), "gamma_control": (2,), "gamma_fourier": (4,), "y_sigma": ()}
    data = {}
    for v, sh in shapes.items():
        x = rng.standard_normal((c, n, *sh))
        if bad_chain:
            x[0] += 5.0                                  # one chain far away: R-hat large
        data[v] = (("chain", "draw", *[f"{v}_d{i}" for i in range(len(sh))]), x)
    div = np.zeros((c, n), dtype=bool)
    div[0, :3] = divergent
    return xr.DataTree.from_dict({"posterior": xr.Dataset(data),
                                  "sample_stats": xr.Dataset({"diverging": (("chain", "draw"), div)})})


def test_diagnostics_gate():
    ok = ev.diagnostics(_fake_idata(False))
    assert ok["passes"] and ok["divergences"] == 0 and ok["min_ess_tail"] > ev.LIMITS["ess_tail"]
    assert not ev.diagnostics(_fake_idata(True))["passes"]
    assert not ev.diagnostics(_fake_idata(False, bad_chain=True))["passes"]


def test_prior_sets_and_variance():
    assert fit.PRIORS_B["intercept"] == ("Normal", {"mu": 0.5, "sigma": 0.25})
    assert fit.PRIORS_B["adstock_alpha"] == fit.PRIORS_A["adstock_alpha"]
    assert abs(fit.prior_variance(("Normal", {"mu": 0, "sigma": 0.25})) - 0.0625) < 1e-12
    assert abs(fit.prior_variance(("Gamma", {"alpha": 3.0, "beta": 1.0})) - 3.0) < 1e-9
    df = pd.read_csv(fit.ROOT / "data" / "synthetic_mmm.csv", parse_dates=["date"])
    mmm = fit.build_mmm("B")
    mmm.build_model(df.drop(columns="sales"), df["sales"])
    assert mmm.model_config["saturation_beta"].parameters["sigma"] == 0.5
    fit.check_controls(df.drop(columns="sales"))


def test_prior_check_criterion():
    from src.mmm import prior_check as pc
    rng = np.random.default_rng(0)
    good = rng.normal(0.8, 0.25, (200, 50))
    r = pc.criterion(good, y_min_obs=0.6)
    assert r["passes"] and r["p_neg"] < 0.05 and r["p_gt2"] < 0.10
    wide = rng.normal(2.0, 4.0, (200, 50))                  # too many negatives and > 2
    r = pc.criterion(wide, y_min_obs=0.6)
    assert not r["pass_p_neg"] and not r["pass_p_gt2"] and not r["passes"]
    narrow = rng.normal(0.9, 0.01, (200, 50))               # band misses observed minimum
    r = pc.criterion(narrow, y_min_obs=0.5)
    assert r["pass_p_neg"] and r["pass_p_gt2"] and not r["pass_band"] and not r["passes"]
