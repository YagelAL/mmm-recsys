"""Diagnostics and ground-truth recovery for the synthetic MMM fit (Phase 2).

The synthetic data come from the model's own structure with low noise: a well-specified best case.
Recovery here checks the inference machinery only, not robustness to a wrong model.

Reads the saved NetCDF posterior, data CSV and data/ground_truth.json; writes
results/mmm_synthetic_recovery.json and results/plots/phase2_*.png. Model-space values
(alpha, lam, beta, intercept, gammas, sigma) are compared with the planted ones directly;
contribution shares use per-draw channel totals in original sales units (x target scale T).
Intervals are 94% HDIs from arviz (`az.hdi(prob=0.94)`).

Diagnostics gate (`LIMITS`): max R-hat <= 1.01, min ESS bulk >= 400 AND min ESS tail >= 400,
zero divergences. The 400 floor is the common rule of thumb of about 100 effective draws per
chain for 4 chains (Vehtari et al. 2021); it is a project choice, not from the plan.
Headline recovery count is over ALL 24 quantities (12 alpha/lam/beta, intercept, 2 control
gammas, 4 Fourier gammas, sigma, 4 shares of media contribution). Posterior predictive
coverage / R2 / MAPE are IN-SAMPLE fit diagnostics, not accuracy. Per-parameter prior-to-
posterior contraction (1 - post_var / prior_var) shows which parameters the data inform.
"""
import argparse
import json
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
PROB = 0.94
FREE_VARS = ["intercept_contribution", "adstock_alpha", "saturation_lam", "saturation_beta",
             "gamma_control", "gamma_fourier", "y_sigma"]
LIMITS = {"rhat": 1.01, "ess_bulk": 400, "ess_tail": 400, "divergences": 0}


def hdi_bounds(draws: np.ndarray, prob: float = PROB) -> tuple[float, float]:
    """94% HDI of a 1-D array of draws via arviz."""
    da = xr.DataArray(draws.reshape(1, -1), dims=("chain", "draw"))
    h = az.hdi(da, prob=prob)
    return float(h.sel(ci_bound="lower")), float(h.sel(ci_bound="upper"))


def recovery_row(draws: np.ndarray, true: float) -> dict:
    """Posterior summary of one quantity against its true value."""
    lo, hi = hdi_bounds(draws)
    mean = float(np.mean(draws))
    return {"true": float(true), "post_mean": mean, "post_sd": float(np.std(draws, ddof=1)),
            "hdi94_low": lo, "hdi94_high": hi, "true_in_hdi": bool(lo <= true <= hi),
            "abs_error": abs(mean - true),
            "rel_error": abs(mean - true) / abs(true) if true != 0 else None}


def flat(da: xr.DataArray) -> np.ndarray:
    return da.stack(s=("chain", "draw")).values


def diagnostics(idata) -> dict:
    """Max R-hat, min bulk/tail ESS, divergences over all sampled parameters, plus per-variable."""
    post = idata["posterior"].to_dataset()[FREE_VARS]
    rhat, essb, esst = az.rhat(post), az.ess(post, method="bulk"), az.ess(post, method="tail")
    per_var = {v: {"max_rhat": float(rhat[v].max()), "min_ess_bulk": float(essb[v].min()),
                   "min_ess_tail": float(esst[v].min())} for v in FREE_VARS}
    div = int(idata["sample_stats"]["diverging"].sum())
    out = {"max_rhat": max(d["max_rhat"] for d in per_var.values()),
           "min_ess_bulk": min(d["min_ess_bulk"] for d in per_var.values()),
           "min_ess_tail": min(d["min_ess_tail"] for d in per_var.values()),
           "divergences": div, "per_variable": per_var}
    out["passes"] = bool(out["max_rhat"] <= LIMITS["rhat"] and div == LIMITS["divergences"]
                         and out["min_ess_bulk"] >= LIMITS["ess_bulk"]
                        and out["min_ess_tail"] >= LIMITS["ess_tail"])
    return out


def ppc(idata, y: np.ndarray, T: float, seed: int = 0) -> dict:
    """y_rep = (mu + sigma*eps)*T per draw; coverage of observed y in the 94% (equal-tail) band."""
    post = idata["posterior"]
    mu, sig = flat(post["mu"]), flat(post["y_sigma"])          # (date, s), (s,)
    rng = np.random.default_rng(seed)
    y_rep = (mu + sig[None, :] * rng.standard_normal(mu.shape)) * T
    lo, hi = np.quantile(y_rep, [(1 - PROB) / 2, 1 - (1 - PROB) / 2], axis=1)
    cover = float(np.mean((y >= lo) & (y <= hi)))
    resid = y - mu.mean(axis=1) * T
    return {"in_sample": True, "coverage_94": cover, "n_obs": int(len(y)), "mean_band_lo": lo, "mean_band_hi": hi,
            "y_rep_mean": y_rep.mean(axis=1), "r2_mean_prediction": float(1 - resid.var() / y.var()),
            "mape_mean_prediction": float(np.mean(np.abs(resid / y)))}


def share_recovery(channel_contribution: xr.DataArray, T: float, truth_channels: dict) -> dict:
    """Per-channel total contribution and share of media, with HDI, against the planted values."""
    tot = flat(channel_contribution.sum("date")) * T           # (channel, s)
    names = list(channel_contribution.coords["channel"].values)
    shares = tot / tot.sum(axis=0, keepdims=True)
    out = {}
    for i, c in enumerate(names):
        out[c] = {"share_of_media": recovery_row(shares[i], truth_channels[c]["share_of_media_contribution"]),
                  "total_contribution": recovery_row(tot[i], truth_channels[c]["total_contribution"])}
    return out


def param_recovery(post, truth: dict) -> dict:
    """alpha, lam, beta per channel; intercept; gamma_control; gamma_fourier; sigma."""
    out = {}
    for name, key in [("adstock_alpha", "adstock_alpha"), ("saturation_lam", "saturation_lam"),
                      ("saturation_beta", "saturation_beta")]:
        da = post[name]
        out[name] = {c: recovery_row(flat(da.sel(channel=c)), truth["channels"][c][key])
                     for c in da.coords["channel"].values}
    out["intercept"] = recovery_row(flat(post["intercept_contribution"]), truth["intercept"])
    out["gamma_control"] = {k: recovery_row(flat(post["gamma_control"].sel(control=k)), truth["gamma_control"][k])
                            for k in post["gamma_control"].coords["control"].values}
    out["gamma_fourier"] = {k: recovery_row(flat(post["gamma_fourier"].sel(fourier_mode=k)), truth["gamma_fourier"][k])
                            for k in post["gamma_fourier"].coords["fourier_mode"].values}
    sig = recovery_row(flat(post["y_sigma"]), truth["sigma"])
    if "realized_noise_sd_scaled" in truth:
        sig["realized_noise_sd_scaled"] = truth["realized_noise_sd_scaled"]
        sig["true_realized_in_hdi"] = bool(sig["hdi94_low"] <= truth["realized_noise_sd_scaled"] <= sig["hdi94_high"])
    out["sigma"] = sig
    return out


ALL24_KEYS = ["adstock_alpha", "saturation_lam", "saturation_beta", "intercept",
              "gamma_control", "gamma_fourier", "sigma"]


def all_rows(rep: dict) -> dict:
    """Flat {name: recovery_row} over the 24 headline quantities (params + shares of media)."""
    rows = {}
    for k in ALL24_KEYS:
        v = rep["params"][k]
        if "true" in v:
            rows[k] = v
        else:
            rows.update({f"{k}/{c}": r for c, r in v.items()})
    rows.update({f"share_of_media/{c}": v["share_of_media"] for c, v in rep["contribution"].items()})
    return rows


def contraction(post, priors: str) -> dict:
    """1 - post_var / prior_var per parameter (near 0 = posterior is the prior)."""
    from src.mmm.fit import PRIOR_SETS, prior_variance
    pr = PRIOR_SETS[priors]
    out = {}
    for name, var, key in [("adstock_alpha", "adstock_alpha", "adstock_alpha"),
                           ("saturation_lam", "saturation_lam", "saturation_lam"),
                           ("saturation_beta", "saturation_beta", "saturation_beta"),
                           ("gamma_control", "gamma_control", "gamma_control"),
                           ("gamma_fourier", "gamma_fourier", "gamma_fourier")]:
        pv = prior_variance(pr[key])
        da = post[var]
        dim = [d for d in da.dims if d not in ("chain", "draw")][0]
        out[name] = {str(c): 1 - float(flat(da.sel({dim: c})).var(ddof=1)) / pv for c in da.coords[dim].values}
    out["intercept"] = 1 - float(flat(post["intercept_contribution"]).var(ddof=1)) / prior_variance(pr["intercept"])
    out["sigma"] = 1 - float(flat(post["y_sigma"]).var(ddof=1)) / prior_variance(pr["y_sigma"])
    return out


def known_media_check(df: pd.DataFrame, truth: dict, post) -> dict:
    """Least squares of (sales - TRUE media)/T on intercept, controls, Fourier terms.

    Shows how much of a control/seasonality miss is noise alone, even with media known exactly.
    Uses the planted truth, so it is an evaluation-side check only (never a fit input).
    """
    from src.mmm.simulate import fourier_terms
    T = float(truth["target_scale_T"])
    media = sum(np.array(v) for v in truth["weekly_channel_contribution"].values())
    z = (df["sales"].to_numpy() - media) / T
    four = fourier_terms(pd.DatetimeIndex(df["date"]))
    names = ["intercept", "price_index", "trend", "sin_1", "sin_2", "cos_1", "cos_2"]
    A = np.column_stack([np.ones(len(df)), df["price_index"], df["trend"], four])
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    resid = z - A @ coef
    se = np.sqrt(np.diag(np.linalg.inv(A.T @ A)) * resid.var(ddof=A.shape[1]))
    tru = {"intercept": truth["intercept"], **truth["gamma_control"], **truth["gamma_fourier"]}
    mm = {"intercept": float(flat(post["intercept_contribution"]).mean())}
    mm.update({k: float(flat(post["gamma_control"].sel(control=k)).mean()) for k in ("price_index", "trend")})
    mm.update({k: float(flat(post["gamma_fourier"].sel(fourier_mode=k)).mean()) for k in names[3:]})
    return {n: {"ols_known_media": float(c), "ols_se": float(s_), "true": float(tru[n]),
                "z_vs_true": float((c - tru[n]) / s_), "mmm_post_mean": mm[n]}
            for n, c, s_ in zip(names, coef, se)}


def correlations(post, T: float) -> dict:
    """Posterior correlations: search beta / search share vs trend, sin_1, and vs other totals."""
    beta = flat(post["saturation_beta"].sel(channel="search"))
    trend = flat(post["gamma_control"].sel(control="trend"))
    sin1 = flat(post["gamma_fourier"].sel(fourier_mode="sin_1"))
    tot = flat(post["channel_contribution"].sum("date")) * T
    names = list(post["channel_contribution"].coords["channel"].values)
    share = tot / tot.sum(axis=0, keepdims=True)
    i = names.index("search")
    r = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    out = {"search_beta_vs_gamma_trend": r(beta, trend), "search_beta_vs_gamma_sin_1": r(beta, sin1),
           "search_share_vs_gamma_trend": r(share[i], trend), "search_share_vs_gamma_sin_1": r(share[i], sin1)}
    out.update({f"search_share_vs_total_{c}": r(share[i], tot[j]) for j, c in enumerate(names) if c != "search"})
    return out


def data_scales(truth: dict) -> dict:
    """Media signal and noise sd in original sales units (so no number is quoted without a JSON)."""
    media = sum(np.array(v) for v in truth["weekly_channel_contribution"].values())
    return {"media_total_weekly_sd": float(np.std(media, ddof=1)),
            "noise_sd_planted": float(truth["sigma"] * truth["target_scale_T"]),
            "noise_sd_realized": float(truth["realized_noise_sd"])}


def evaluate(idata, df: pd.DataFrame, truth: dict, meta: dict, extras: bool = True) -> tuple[dict, dict]:
    """Full recovery report (JSON-able) and the PPC arrays for plotting."""
    T = float(truth["target_scale_T"])
    assert abs(df["sales"].max() - T) < 1e-6, "data and ground truth disagree on T"
    post = idata["posterior"]
    p = ppc(idata, df["sales"].to_numpy(), T)
    arrays = {k: p.pop(k) for k in ("mean_band_lo", "mean_band_hi", "y_rep_mean")}
    rep = {"sampler_settings": meta, "diagnostics": diagnostics(idata), "ppc": p,
           "params": param_recovery(post, truth),
           "contribution": share_recovery(post["channel_contribution"], T, truth["channels"])}
    flags = [v["true_in_hdi"] for d in (rep["params"]["adstock_alpha"], rep["params"]["saturation_lam"],
             rep["params"]["saturation_beta"]) for v in d.values()]
    flags += [v["share_of_media"]["true_in_hdi"] for v in rep["contribution"].values()]
    rep["n_checked_inside_hdi_alpha_lam_beta_share"] = {"inside": int(sum(flags)), "total": len(flags)}
    rows = all_rows(rep)
    rep["n_inside_hdi_all24"] = {"inside": int(sum(r["true_in_hdi"] for r in rows.values())), "total": len(rows),
                                 "missed": [k for k, r in rows.items() if not r["true_in_hdi"]]}
    if extras:
        rep["contraction"] = contraction(post, meta.get("priors", "A"))
        rep["known_media_ols_check"] = known_media_check(df, truth, post)
        rep["posterior_correlations"] = correlations(post, T)
        rep["data_scales"] = data_scales(truth)
    return rep, arrays


def make_plots(rep: dict, arrays: dict, df: pd.DataFrame, outdir: Path, tag: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.fill_between(df["date"], arrays["mean_band_lo"], arrays["mean_band_hi"], alpha=0.3,
                    label="94% PPC interval")
    ax.plot(df["date"], arrays["y_rep_mean"], lw=1, label="posterior predictive mean")
    ax.plot(df["date"], df["sales"], "k.", ms=4, label="observed")
    ax.set(title=f"In-sample posterior predictive check (coverage {rep['ppc']['coverage_94']:.3f})", ylabel="sales")
    ax.legend(); fig.tight_layout(); fig.savefig(outdir / f"phase2_ppc{tag}.png", dpi=120); plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
    gam = {f"ctrl:{k}": v for k, v in rep["params"]["gamma_control"].items()}
    gam.update({f"four:{k}": v for k, v in rep["params"]["gamma_fourier"].items()})
    for ax, name in zip(axes, ["adstock_alpha", "saturation_lam", "saturation_beta", "gamma"]):
        rows = gam if name == "gamma" else rep["params"][name]
        for i, (c, r) in enumerate(rows.items()):
            ax.plot([r["hdi94_low"], r["hdi94_high"]], [i, i], lw=3, color="C0" if r["true_in_hdi"] else "C3")
            ax.plot(r["post_mean"], i, "o", color="k")
            ax.plot(r["true"], i, "*", color="gold", ms=13, mec="k")
        ax.set_yticks(range(len(rows)), list(rows)); ax.set_title(name)
    fig.suptitle("Posterior mean and 94% HDI (red = truth outside), star = planted truth")
    fig.tight_layout(); fig.savefig(outdir / f"phase2_posterior_vs_truth{tag}.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    rows = {c: v["share_of_media"] for c, v in rep["contribution"].items()}
    for i, (c, r) in enumerate(rows.items()):
        ax.plot([r["hdi94_low"], r["hdi94_high"]], [i, i], lw=3, color="C0" if r["true_in_hdi"] else "C3")
        ax.plot(r["post_mean"], i, "o", color="k")
        ax.plot(r["true"], i, "*", color="gold", ms=13, mec="k")
    ax.set_yticks(range(len(rows)), list(rows)); ax.set(title="Share of media contribution: posterior (94% HDI) vs truth", xlabel="share")
    fig.tight_layout(); fig.savefig(outdir / f"phase2_contribution_shares{tag}.png", dpi=120); plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--nc", default=str(ROOT / "results" / "models" / "mmm_synthetic.nc"))
    p.add_argument("--csv", default=str(ROOT / "data" / "synthetic_mmm.csv"))
    p.add_argument("--truth", default=str(ROOT / "data" / "ground_truth.json"))
    p.add_argument("--out", default=str(ROOT / "results" / "mmm_synthetic_recovery.json"))
    p.add_argument("--plots", default=str(ROOT / "results" / "plots"))
    p.add_argument("--tag", default="", help="suffix for plot file names, e.g. _A")
    a = p.parse_args()
    idata = az.from_netcdf(a.nc)
    df = pd.read_csv(a.csv, parse_dates=["date"])
    truth = json.loads(Path(a.truth).read_text())
    meta = json.loads(Path(a.nc).with_suffix(".json").read_text())
    rep, arrays = evaluate(idata, df, truth, meta)
    Path(a.out).write_text(json.dumps(rep, indent=2))
    make_plots(rep, arrays, df, Path(a.plots), a.tag)
    d = rep["diagnostics"]
    print("diagnostics", {k: d[k] for k in ("max_rhat", "min_ess_bulk", "min_ess_tail", "divergences", "passes")})
    print("in-sample ppc coverage", rep["ppc"]["coverage_94"], "inside HDI (old 16)",
          rep["n_checked_inside_hdi_alpha_lam_beta_share"], "all24", rep["n_inside_hdi_all24"])


if __name__ == "__main__":
    main()
