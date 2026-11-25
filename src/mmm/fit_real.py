"""Phase 3: fit the same MMM (prior set B, l_max=8, yearly Fourier 2) on Robyn's SIMULATED weekly data.

Stages (CLI `--stage`): prior (prior predictive check, same written criterion as Phase 2, must
pass before any fit), fit (holdout fit on first 196 weeks + full 208-week fit, JSON), all.
Holdout = last 12 weeks.

GLOBAL RULE (PROTOCOL.md, 2026-11-25, Phase 3 fix round 1): every real-data fit (holdout and full,
and any Phase 4 refit) uses target_accept 0.99, tune 1500, draws 1000, 4 chains, seed 42, ONE run.
If 0.99 fails the diagnostics gate: stop and report, no further sampler retries (next step would be
a reparameterisation). The earlier 0.9 and 0.95 runs are kept in the JSON under
`diagnostics_history`. DISCLOSURE: a reviewer scratch run had already seen seed 42 pass at 0.99
(sampling is deterministic), so the outcome was known before the rule was written. target_accept
only changes the step size, not the model. backups/mmm_real_fit.json_prerun1 is discarded
(unreproducible, provenance unknown).

Holdout prediction: `MMM.sample_posterior_predictive(X_holdout, include_last_observations=True)`
(pymc_marketing 1.3.0). The library prepends the last `l_max` = 8 TRAINING weeks (spend, controls)
to the holdout rows, so the geometric adstock carries over from the end of training; those 8 rows
are dropped from the output. Checked here against predicting the full 208-week X with the training
model (rows 196-207 there have the exact carry-over): `carryover_check` in the JSON.
Metrics: MAPE = mean(|y - yhat| / |y|); R2 = 1 - SSE/SST with SST around the holdout mean;
yhat = posterior mean of the predictive draws; coverage = share of holdout points inside the
equal-tail 94% predictive interval (includes observation noise). In-sample numbers are labelled.
Note the target scale T = max(training revenue) (library scaling).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.mmm import evaluate as ev
from src.mmm import fit as F
from src.mmm import prior_check as PC
from src.mmm import baselines_real as BR
from src.mmm import real_data as RD

ROOT = RD.ROOT
SEED = 42
PRIORS = "B"
SAMPLER = {"chains": 4, "tune": 1500, "draws": 1000}
TARGET_ACCEPT = 0.99  # global rule, see module docstring
HISTORY_SRC = ROOT / "backups" / "mmm_real_fit.json_pre_p3fix1"


def build_mmm_real(priors: str = PRIORS):
    from pymc_marketing.mmm import GeometricAdstock, LogisticSaturation
    from pymc_marketing.mmm.mmm import MMM
    return MMM(date_column="date", channel_columns=RD.CHANNELS,
               adstock=GeometricAdstock(l_max=F.L_MAX), saturation=LogisticSaturation(),
               yearly_seasonality=F.YEARLY_FOURIER, control_columns=RD.CONTROLS,
               target_column="revenue", model_config=F.model_config(priors))


def check_controls(X: pd.DataFrame) -> float:
    m = float(X[RD.CONTROLS].abs().max().max())
    if m > F.MAX_ABS_CONTROL:
        raise ValueError(f"controls max |value| {m:.2f} > {F.MAX_ABS_CONTROL}")
    return m


def metrics(y: np.ndarray, yhat: np.ndarray) -> dict:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    sse, sst = float(np.sum((y - yhat) ** 2)), float(np.sum((y - y.mean()) ** 2))
    return {"mape": float(np.mean(np.abs(y - yhat) / np.abs(y))), "r2": 1.0 - sse / sst,
            "rmse": float(np.sqrt(sse / len(y))), "n": int(len(y))}


def coverage(y: np.ndarray, draws: np.ndarray, prob: float = ev.PROB) -> float:
    """draws shape (n_points, n_samples)."""
    lo, hi = np.quantile(draws, [(1 - prob) / 2, 1 - (1 - prob) / 2], axis=1)
    return float(np.mean((y >= lo) & (y <= hi)))


def prior_stage(draws: int = 2000, seed: int = 123) -> dict:
    raw = RD.load_raw()
    n_tr = len(raw) - RD.N_HOLDOUT
    out = {"criterion_limits": PC.LIMITS, "draws": draws, "seed": seed, "source": RD.SOURCE, "simulated": True, "sets": {}}
    for name, sl in [("train_196w", slice(0, n_tr)), ("full_208w", slice(0, len(raw)))]:
        Xf, yf, _ = RD.prepare(raw, sl)       # scaling on these weeks; trend on the full index, as in the fits
        X, y = Xf.iloc[sl], yf.iloc[sl]
        T = float(y.max()); ymin = float((y / T).min())
        import pymc as pm
        mmm = build_mmm_real("B"); mmm.build_model(X, y)
        with mmm.model:
            pp = pm.sample_prior_predictive(draws=draws, random_seed=seed)
        v = pp["prior_predictive"]["y"].values
        out["sets"][name] = {"B": PC.criterion(v.reshape(-1, v.shape[-1]), ymin), "max_abs_control": check_controls(X)}
    out["priors_B"] = {n: list(v) for n, v in F.PRIORS_B.items()}
    out["gate_passes"] = bool(out["sets"]["train_196w"]["B"]["passes"])
    (ROOT / "results" / "mmm_real_prior_predictive.json").write_text(json.dumps(out, indent=2))
    return out


def fit_one(X, y, target_accept, seed=SEED):
    check_controls(X)
    mmm = build_mmm_real(PRIORS)
    t0 = time.time()
    idata = mmm.fit(X, y, target_accept=target_accept, random_seed=seed, progressbar=False, **SAMPLER)
    return mmm, idata, round(time.time() - t0, 1)


def holdout_predict(mmm, X_hold, seed=0, var="y"):
    """Draws of `var` ("y" predictive incl. noise, "mu" noise-free mean) in scaled units, (n_hold, n_samples)."""
    pp = mmm.sample_posterior_predictive(X_hold, extend_idata=False, combined=True, var_names=[var],
                                         include_last_observations=True, random_seed=seed, progressbar=False)
    return pp[var].transpose("date", "sample").values


def carryover_check(mmm, X_full, X_hold, T, seed=0):
    """Noise-free mean `mu` with include_last_observations vs predicting the full X (exact carry-over)."""
    a = holdout_predict(mmm, X_hold, seed, "mu").mean(axis=1) * T
    pp = mmm.sample_posterior_predictive(X_full, extend_idata=False, combined=True, var_names=["mu"],
                                         random_seed=seed, progressbar=False)
    b = pp["mu"].transpose("date", "sample").values[-len(X_hold):].mean(axis=1) * T
    return {"max_abs_diff": float(np.max(np.abs(a - b))), "max_rel_diff": float(np.max(np.abs(a - b) / b)),
            "n_points": int(len(a))}


def share_summary(idata, T):
    cc = idata["posterior"]["channel_contribution"]
    tot = ev.flat(cc.sum("date")) * T
    names = [str(c) for c in cc.coords["channel"].values]
    shares = tot / tot.sum(axis=0, keepdims=True)
    out = {}
    for i, c in enumerate(names):
        lo, hi = ev.hdi_bounds(shares[i]); tlo, thi = ev.hdi_bounds(tot[i])
        out[c] = {"share_of_media_mean": float(shares[i].mean()), "share_hdi94": [lo, hi],
                  "total_contribution_mean": float(tot[i].mean()), "total_contribution_hdi94": [tlo, thi]}
    return out


def run_fits(target_accept: float) -> dict:
    raw = RD.load_raw()
    n_tr = len(raw) - RD.N_HOLDOUT
    Xh_all, y_all, sc_h = RD.prepare(raw, slice(0, n_tr))          # scaling from training weeks only
    Xtr, ytr, Xho, yho = RD.split_holdout(Xh_all, y_all)
    Xf, yf, sc_f = RD.prepare(raw, None)
    res = {"target_accept": target_accept}
    mmm, idata, rt = fit_one(Xtr, ytr, target_accept)
    T = float(ytr.max())
    d = ev.diagnostics(idata)
    ins = ev.ppc(idata, ytr.values, T)
    yd = holdout_predict(mmm, Xho)
    yhat = yd.mean(axis=1) * T
    ydraws = yd * T
    base = BR.holdout_baselines(raw)
    cv = base.pop("_holdout_cv")
    lo94, hi94 = np.quantile(ydraws, 0.03, axis=1), np.quantile(ydraws, 0.97, axis=1)
    cov = coverage(yho.values, ydraws)
    res["holdout_fit"] = {
        "train_weeks": int(len(ytr)), "train_dates": [str(Xtr.date.iloc[0].date()), str(Xtr.date.iloc[-1].date())],
        "holdout_dates": [str(Xho.date.iloc[0].date()), str(Xho.date.iloc[-1].date())],
        "target_scale_T": T, "control_scales_train": sc_h, "runtime_seconds": rt, "diagnostics": d,
        "holdout": {**metrics(yho.values, yhat), "coverage_94": cov,
                    "naive_train_mean_mape": base["training_mean"]["mape"],
                    "naive_last_value_mape": base["last_value"]["mape"],
                    "coverage_note": {"p_all_12_covered_if_nominal_0.94": 0.94 ** len(yho),
                                      "mean_interval_width_over_actual": float(np.mean((hi94 - lo94) / yho.values))},
                    "holdout_revenue_cv": cv["holdout"], "train_revenue_cv": cv["train"],
                    "predicted_mean": yhat.tolist(), "actual": yho.values.tolist(),
                    "pred_lo94": lo94.tolist(), "pred_hi94": hi94.tolist()},
        "holdout_baselines": base,
        "sigma_times_T_posterior_mean": float(ev.flat(idata["posterior"]["y_sigma"]).mean() * T),
        "in_sample": {"label": "IN-SAMPLE (training weeks, not accuracy)", "coverage_94": ins["coverage_94"],
                      "r2": ins["r2_mean_prediction"], "mape": ins["mape_mean_prediction"], "n": ins["n_obs"]},
        "carryover_check": carryover_check(mmm, Xh_all, Xho, T),
    }
    p = ROOT / "results" / "models" / "mmm_real_holdout.nc"
    p.parent.mkdir(parents=True, exist_ok=True)
    idata.to_netcdf(str(p))
    mmm2, idata2, rt2 = fit_one(Xf, yf, target_accept)
    T2 = float(yf.max())
    d2 = ev.diagnostics(idata2)
    ins2 = ev.ppc(idata2, yf.values, T2)
    res["full_fit"] = {"weeks": int(len(yf)), "dates": [str(Xf.date.iloc[0].date()), str(Xf.date.iloc[-1].date())],
                       "target_scale_T": T2, "control_scales": sc_f, "runtime_seconds": rt2, "diagnostics": d2,
                       "sigma_times_T_posterior_mean": float(ev.flat(idata2["posterior"]["y_sigma"]).mean() * T2),
                       "in_sample": {"label": "IN-SAMPLE (all weeks, not accuracy)", "coverage_94": ins2["coverage_94"],
                                     "r2": ins2["r2_mean_prediction"], "mape": ins2["mape_mean_prediction"], "n": ins2["n_obs"]},
                       "media_contribution_share": share_summary(idata2, T2)}
    idata2.to_netcdf(str(ROOT / "results" / "models" / "mmm_real_full.nc"))
    res["passes"] = bool(d["passes"] and d2["passes"])
    return res


def history_from_old() -> dict:
    """0.9 and 0.95 diagnostics (both fits) and holdout metrics from the pre-fix JSON; prerun1 flagged."""
    old = json.loads(HISTORY_SRC.read_text())
    h = {}
    for k, r in old["runs"].items():
        h[k] = {"holdout_fit": {"diagnostics": r["holdout_fit"]["diagnostics"],
                                "holdout": {m: r["holdout_fit"]["holdout"][m] for m in ("mape", "r2", "rmse", "coverage_94")}},
                "full_fit": {"diagnostics": r["full_fit"]["diagnostics"],
                             "media_contribution_share": {c: v["share_of_media_mean"] for c, v in r["full_fit"]["media_contribution_share"].items()}}}
    h["prerun1"] = {"status": "discarded: unreproducible, provenance unknown", "file": "backups/mmm_real_fit.json_prerun1"}
    return h


NOTES = ("Holdout uses the ACTUAL future values of competitor_sales_B and newsletter (and events, trend): "
         "it is a fit-to-new-weeks check, not a forecast. The 12 holdout weeks are low-variance (CV values "
         "saved in holdout_fit.holdout). Holdout accuracy does not validate the channel split. "
         "The data is simulated by Meta Robyn.")


def fit_stage() -> dict:
    pp = json.loads((ROOT / "results" / "mmm_real_prior_predictive.json").read_text())
    if not pp["gate_passes"]:
        raise SystemExit("prior predictive check failed for B: stop and report")
    hist = history_from_old()
    t0 = time.time()
    final = run_fits(TARGET_ACCEPT)
    out = {"source": RD.SOURCE, "licence": "MIT", "simulated": True,
           "note": "Robyn's dt_simulated_weekly.csv is itself simulated data, not real company sales",
           "notes": NOTES,
           "channels": RD.CHANNELS, "controls": RD.CONTROLS, "excluded_non_spend": RD.EXCLUDED_NON_SPEND,
           "priors": PRIORS, "adstock": "GeometricAdstock l_max=8", "saturation": "LogisticSaturation",
           "yearly_seasonality": F.YEARLY_FOURIER, "seed": SEED, "sampler": SAMPLER,
           "global_rule": "target_accept 0.99, tune 1500, draws 1000, 4 chains, seed 42, one run (PROTOCOL.md 2026-11-25)",
           "final_run_target_accept": final["target_accept"], "gate_passed": final["passes"],
           "total_runtime_seconds": round(time.time() - t0, 1), "final": final,
           "diagnostics_history": hist,
           "models": {"holdout": "results/models/mmm_real_holdout.nc", "full": "results/models/mmm_real_full.nc"}}
    (ROOT / "results" / "mmm_real_fit.json").write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["prior", "fit", "all"], default="all")
    a = p.parse_args()
    if a.stage in ("prior", "all"):
        r = prior_stage()
        print(json.dumps({k: v["B"] for k, v in r["sets"].items()}, indent=1))
        if not r["gate_passes"]:
            print("PRIOR CHECK FAILED: stopping"); sys.exit(2)
    if a.stage in ("fit", "all"):
        o = fit_stage()
        print(json.dumps({"gate": o["gate_passed"], "runtime": o["total_runtime_seconds"],
                          "holdout": {k: v for k, v in o["final"]["holdout_fit"]["holdout"].items() if not isinstance(v, list)}}, indent=1))


if __name__ == "__main__":
    main()
