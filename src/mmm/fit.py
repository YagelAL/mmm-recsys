"""Fit the Bayesian MMM on the synthetic data (Phase 2).

The synthetic data come from the model's own structure with low noise: a well-specified best case.
Recovery here checks the inference machinery only, not robustness to a wrong model.

Model: pymc_marketing 1.3.0 `MMM`, GeometricAdstock(l_max=8) + LogisticSaturation,
yearly Fourier seasonality (2 orders), controls price_index + trend. Everything below is in
the model's scaled space: sales / T (T = max sales), spend / max spend per channel; controls
are used raw by the library (here |price_index| <= 1.2 and trend in [0, 1], so they are already
on a ~max-abs scale of 1 and need no extra scaling; `check_controls` refuses larger ones).

TWO PRIOR SETS (select with `priors="A"|"B"`, CLI `--priors`):

  A = library defaults (vague in scaled space): intercept Normal(0,2), adstock_alpha Beta(1,3),
      saturation_lam Gamma(3,1), saturation_beta HalfNormal(2), gamma_control Normal(0,2),
      gamma_fourier Laplace(0,1), likelihood sigma HalfNormal(2).
  B = PRIMARY set: scale priors set by a written, truth-blind, scale-based
      rule; shape priors kept at library default on purpose because the truth was already
      known. Rule: sales/T lies in about [0.5, 1], so the intercept is centred at 0.5 with
      sd 0.25; one channel adds at most a fraction of max sales (beta HalfNormal(0.5));
      controls and Fourier terms are small corrections on the scale of the target
      (Normal(0, 0.25) and Normal(0, 0.1)); noise sd is a small fraction of max sales
      (HalfNormal(0.1)). adstock_alpha Beta(1,3) and saturation_lam Gamma(3,1) stay at
      library default. B is fixed; it is not to be changed after looking at results.

PRIOR PREDICTIVE ACCEPTANCE CRITERION (written before checking, see prior_check.py):
  pooled prior predictive y/T over all weeks with the real X must satisfy
  P(y/T < 0) <= 5%, P(y/T > 2) <= 10%, and the pooled 3%-97% band must contain
  [min observed y/T, 1]. ground_truth.json is never used for it.

Sampler: PyMC NUTS, 4 chains, tune >= 1500, draws >= 1000, fixed seed. Diagnostics gate (see
evaluate.py): max R-hat <= 1.01, min ESS bulk AND tail >= 400, zero divergences. Output:
NetCDF (no pickle) plus a small JSON with sampler settings and wall time.
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CHANNELS = ["search", "social", "display", "tv"]
CONTROLS = ["price_index", "trend"]
L_MAX = 8
YEARLY_FOURIER = 2
MAX_ABS_CONTROL = 1.5

# Prior sets as plain specs: name -> (distribution, params). Used to build the model config and
# to compute prior variances (evaluate.py contraction) and prior predictive checks.
PRIORS_A = {
    "intercept": ("Normal", {"mu": 0.0, "sigma": 2.0}),
    "adstock_alpha": ("Beta", {"alpha": 1.0, "beta": 3.0}),
    "saturation_lam": ("Gamma", {"alpha": 3.0, "beta": 1.0}),
    "saturation_beta": ("HalfNormal", {"sigma": 2.0}),
    "gamma_control": ("Normal", {"mu": 0.0, "sigma": 2.0}),
    "gamma_fourier": ("Laplace", {"mu": 0.0, "b": 1.0}),
    "y_sigma": ("HalfNormal", {"sigma": 2.0}),
}
PRIORS_B = {
    **PRIORS_A,
    "intercept": ("Normal", {"mu": 0.5, "sigma": 0.25}),
    "saturation_beta": ("HalfNormal", {"sigma": 0.5}),
    "gamma_control": ("Normal", {"mu": 0.0, "sigma": 0.25}),
    "gamma_fourier": ("Normal", {"mu": 0.0, "sigma": 0.1}),
    "y_sigma": ("HalfNormal", {"sigma": 0.1}),
}
PRIOR_SETS = {"A": PRIORS_A, "B": PRIORS_B}


def prior_variance(spec: tuple) -> float:
    """Variance of a prior spec (scipy parametrisation per distribution)."""
    from scipy import stats
    dist, p = spec
    d = {"Normal": lambda: stats.norm(p["mu"], p["sigma"]),
         "HalfNormal": lambda: stats.halfnorm(scale=p["sigma"]),
         "Beta": lambda: stats.beta(p["alpha"], p["beta"]),
         "Gamma": lambda: stats.gamma(p["alpha"], scale=1.0 / p["beta"]),
         "Laplace": lambda: stats.laplace(p["mu"], p["b"])}[dist]()
    return float(d.var())


def model_config(priors: str = "A") -> dict:
    """pymc_marketing model_config for prior set A or B (library default keys kept)."""
    from pymc_extras.prior import Prior
    s = PRIOR_SETS[priors]

    def mk(key, **dims):
        return Prior(s[key][0], **s[key][1], **dims)

    return {
        "intercept": mk("intercept"),
        "likelihood": Prior("Normal", sigma=mk("y_sigma"), dims="date"),
        "gamma_control": mk("gamma_control", dims="control"),
        "gamma_fourier": mk("gamma_fourier", dims="fourier_mode"),
        "adstock_alpha": mk("adstock_alpha", dims="channel"),
        "saturation_lam": mk("saturation_lam", dims="channel"),
        "saturation_beta": mk("saturation_beta", dims="channel"),
    }


def build_mmm(priors: str = "A"):
    """MMM with prior set A (library defaults) or B (primary, scale-based)."""
    from pymc_marketing.mmm import GeometricAdstock, LogisticSaturation
    from pymc_marketing.mmm.mmm import MMM

    return MMM(date_column="date", channel_columns=CHANNELS,
               adstock=GeometricAdstock(l_max=L_MAX), saturation=LogisticSaturation(),
               yearly_seasonality=YEARLY_FOURIER, control_columns=CONTROLS,
               target_column="sales", model_config=model_config(priors))


def check_controls(X: pd.DataFrame) -> None:
    """Prior set B assumes controls on a ~max-abs-1 scale; refuse data that violates it."""
    m = float(X[CONTROLS].abs().max().max())
    if m > MAX_ABS_CONTROL:
        raise ValueError(f"controls have max |value| {m:.2f} > {MAX_ABS_CONTROL}; max-abs scale them first")


def load_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path, parse_dates=["date"])
    return df.drop(columns="sales"), df["sales"]


def fit_model(X, y, priors="B", chains=4, tune=1500, draws=1000, target_accept=0.9, seed=42, cores=None):
    """Sample and return (idata, meta); nothing is written."""
    check_controls(X)
    mmm = build_mmm(priors)
    t0 = time.time()
    kw = {} if cores is None else {"cores": cores}
    idata = mmm.fit(X, y, chains=chains, tune=tune, draws=draws,
                    target_accept=target_accept, random_seed=seed, progressbar=False, **kw)
    meta = {"sampler": "pymc NUTS (default)", "priors": priors, "chains": chains, "tune": tune,
            "draws": draws, "target_accept": target_accept, "random_seed": seed,
            "wall_time_seconds": round(time.time() - t0, 1)}
    return idata, meta


def fit(csv: Path, out: Path, priors="B", chains=4, tune=1500, draws=1000, target_accept=0.9, seed=42):
    """Sample, save NetCDF and a meta JSON; return (idata, meta)."""
    X, y = load_data(csv)
    idata, meta = fit_model(X, y, priors, chains, tune, draws, target_accept, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    idata.to_netcdf(str(out))
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return idata, meta


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=str(ROOT / "data" / "synthetic_mmm.csv"))
    p.add_argument("--out", default=str(ROOT / "results" / "models" / "mmm_synthetic.nc"))
    p.add_argument("--priors", choices=["A", "B"], default="B")
    p.add_argument("--chains", type=int, default=4)
    p.add_argument("--tune", type=int, default=1500)
    p.add_argument("--draws", type=int, default=1000)
    p.add_argument("--target-accept", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    _, meta = fit(Path(a.csv), Path(a.out), a.priors, a.chains, a.tune, a.draws, a.target_accept, a.seed)
    print(meta)


if __name__ == "__main__":
    main()
