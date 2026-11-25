"""Prior predictive check for the MMM prior sets (Phase 2 fix 1).

Criterion (fixed before running; never uses ground_truth.json). Pooled prior predictive y/T
over all weeks with the real spend/controls X must satisfy:
  P(y/T < 0) <= 5%,  P(y/T > 2) <= 10%,  and the pooled 3%-97% band contains
  [min observed y/T, 1]   (observed y/T = sales / max sales, computed from the data).
Writes results/mmm_prior_predictive.json and results/plots/phase2_prior_predictive.png.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from src.mmm import fit as F

ROOT = F.ROOT
LIMITS = {"p_neg_max": 0.05, "p_gt2_max": 0.10, "band": [0.03, 0.97]}


def criterion(ratio: np.ndarray, y_min_obs: float) -> dict:
    """Apply the acceptance criterion to pooled prior predictive y/T draws."""
    r = np.asarray(ratio).ravel()
    lo, hi = np.quantile(r, LIMITS["band"])
    out = {"p_neg": float(np.mean(r < 0)), "p_gt2": float(np.mean(r > 2)),
           "band_3_97": [float(lo), float(hi)], "observed_min_ratio": float(y_min_obs),
           "n_pooled_draws": int(r.size)}
    out["pass_p_neg"] = out["p_neg"] <= LIMITS["p_neg_max"]
    out["pass_p_gt2"] = out["p_gt2"] <= LIMITS["p_gt2_max"]
    out["pass_band"] = bool(lo <= y_min_obs and hi >= 1.0)
    out["passes"] = bool(out["pass_p_neg"] and out["pass_p_gt2"] and out["pass_band"])
    return out


def prior_predictive_ratio(X, y, priors: str, draws: int, seed: int) -> np.ndarray:
    """Prior predictive of the scaled target y/T, shape (draws, n_weeks)."""
    import pymc as pm
    mmm = F.build_mmm(priors)
    mmm.build_model(X, y)
    with mmm.model:
        pp = pm.sample_prior_predictive(draws=draws, random_seed=seed)
    v = pp["prior_predictive"]["y"].values        # (chain, draw, date)
    return v.reshape(-1, v.shape[-1])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=str(ROOT / "data" / "synthetic_mmm.csv"))
    p.add_argument("--out", default=str(ROOT / "results" / "mmm_prior_predictive.json"))
    p.add_argument("--plot", default=str(ROOT / "results" / "plots" / "phase2_prior_predictive.png"))
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--seed", type=int, default=123)
    a = p.parse_args()
    X, y = F.load_data(Path(a.csv))
    y_min = float((y / y.max()).min())
    res, ratios = {}, {}
    for s in ("A", "B"):
        ratios[s] = prior_predictive_ratio(X, y, s, a.draws, a.seed)
        res[s] = criterion(ratios[s], y_min)
    out = {"criterion_limits": LIMITS, "draws": a.draws, "seed": a.seed, "data_seed": 0,
           "pooled_over": "all weeks x all draws", "sets": res,
           "priors": {k: {n: list(v) for n, v in F.PRIOR_SETS[k].items()} for k in F.PRIOR_SETS}}
    Path(a.out).write_text(json.dumps(out, indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, s in zip(axes, ("A", "B")):
        r = ratios[s].ravel()
        lo, hi = np.quantile(r, LIMITS["band"])
        ax.hist(np.clip(r, -6, 8), bins=120, color="C0")
        ax.axvline(y_min, color="k", ls="--"); ax.axvline(1, color="k", ls="--")
        ax.axvline(0, color="r"); ax.axvline(2, color="r")
        ax.set_title(f"set {s}: P(<0)={res[s]['p_neg']:.3f} P(>2)={res[s]['p_gt2']:.3f} pass={res[s]['passes']}")
        ax.set_xlabel("prior predictive y/T (clipped to [-6, 8]); dashed = observed range [min, 1]")
    fig.tight_layout(); Path(a.plot).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.plot, dpi=120); plt.close(fig)
    for s in res:
        print(s, res[s])


if __name__ == "__main__":
    main()
