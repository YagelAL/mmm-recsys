import numpy as np

from src.mmm import study_summary as S


def fake(n=10):
    ps = {}
    for s in range(1, n + 1):
        r = {}
        for p in "AB":
            r[p] = {"diagnostics": {"passes": s != 3},
                    "inside": {"a": s % 5 != 0, "sigma": s != 4},
                    "share": {"search": {"error": 0.01 * s - 0.03}, "tv": {"error": -0.01 * (1 if p == "A" else 2)}}}
        ps[str(s)] = r
    return ps


def test_coverage():
    c = S.coverage_table(fake())
    assert c["A"]["quantities"]["a"]["all"] == {"k": 8, "n": 10, "coverage": 0.8}
    assert c["A"]["quantities"]["a"]["passing"]["n"] == 9
    assert c["B"]["lowest_all"]["quantity"] == "a"


def test_bootstrap_and_diff():
    b = S.share_bias(fake(), n_boot=200)
    x = b["A"]["search"]
    assert x["n"] == 10 and x["n_positive"] == 7 and x["ci95"][0] <= x["median"] <= x["ci95"][1]
    assert np.isclose(S.abs_share_diff(fake())["tv"], 0.01)


def test_noise_and_scale():
    sims = {str(s): {"realized_noise_sd": 2500.0 * 1.1, "target_scale_T": 100.0 + s} for s in range(1, 11)}
    n = S.noise_ratio(fake(), sims)
    assert abs(n["per_seed"]["1"]["realized_over_planted"] - 1.1) < 1e-12
    assert n["sigma_misses"]["A"] == ["4"]
    assert S.target_scale(sims)["T_max"] == 110.0
