"""Multi-seed recovery study (Phase 2 fix 1): prior sets A and B on simulated datasets.

Data seeds 1..20 (simulate.simulate(seed)), paired for A and B, sampler seed 42, 4 chains,
tune 1500, draws 1000. No NetCDF saved. Per seed and prior set: diagnostics, inside-94%-HDI
flag for all 24 quantities, share-of-media errors. No seed is ever dropped. If any fit fails
the gates (R-hat > 1.01, divergences > 0, ESS bulk or tail < 400), ONE global rule applies:
all seeds of both sets are refitted at target_accept 0.95 and both runs are reported.
Note: the true parameters are identical across seeds (module constants in simulate.py);
seeds vary spend, price and noise only. Seeds 1-8 were seen in a red-team pilot.
Writes results/mmm_recovery_study.json and results/plots/phase2_recovery_study.png.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.mmm import evaluate as E
from src.mmm import fit as F
from src.mmm.simulate import simulate

GROUPS = {"adstock_alpha": "adstock_alpha/", "saturation_lam": "saturation_lam/",
          "saturation_beta": "saturation_beta/", "intercept": "intercept",
          "gamma_control": "gamma_control/", "gamma_fourier": "gamma_fourier/",
          "sigma": "sigma", "share_of_media": "share_of_media/"}


def one_fit(df, truth, priors, target_accept, seed, cores):
    X, y = df.drop(columns="sales"), df["sales"]
    idata, meta = F.fit_model(X, y, priors, target_accept=target_accept, seed=seed, cores=cores)
    rep, _ = E.evaluate(idata, df, truth, meta, extras=False)
    rows = E.all_rows(rep)
    d = rep["diagnostics"]
    return {"diagnostics": {k: d[k] for k in ("max_rhat", "min_ess_bulk", "min_ess_tail", "divergences", "passes")},
            "inside": {k: r["true_in_hdi"] for k, r in rows.items()},
            "n_inside_all24": rep["n_inside_hdi_all24"]["inside"],
            "share": {c: {"post_mean": v["share_of_media"]["post_mean"], "true": v["share_of_media"]["true"],
                          "error": v["share_of_media"]["post_mean"] - v["share_of_media"]["true"]}
                      for c, v in rep["contribution"].items()},
            "wall_time_seconds": meta["wall_time_seconds"]}


def run(seeds, target_accept, sampler_seed, cores):
    out = {}
    for s in seeds:
        df, truth = simulate(s)
        out[str(s)] = {p: one_fit(df, truth, p, target_accept, sampler_seed, cores) for p in ("A", "B")}
        print("seed", s, {p: (out[str(s)][p]["n_inside_all24"], out[str(s)][p]["diagnostics"]["passes"]) for p in "AB"}, flush=True)
    return out


def pct(a):
    a = np.asarray(a, float)
    return {"median": float(np.median(a)), "p2.5": float(np.percentile(a, 2.5)),
            "p97.5": float(np.percentile(a, 97.5)), "n": int(a.size)}


def aggregate(res: dict) -> dict:
    agg = {}
    for p in ("A", "B"):
        fails = [s for s, r in res.items() if not r[p]["diagnostics"]["passes"]]
        sets = {"all_seeds": list(res), "passing_seeds": [s for s in res if s not in fails]}
        cov = {}
        for sname, ss in sets.items():
            cov[sname] = {}
            for g, key in GROUPS.items():
                flags = [v for s in ss for k, v in res[s][p]["inside"].items()
                         if (k.startswith(key) if key.endswith("/") else k == key)]
                cov[sname][g] = {"coverage": float(np.mean(flags)) if flags else None, "n": len(flags)}
            flags = [v for s in ss for v in res[s][p]["inside"].values()]
            cov[sname]["all24"] = {"coverage": float(np.mean(flags)) if flags else None, "n": len(flags)}
        chans = list(res[next(iter(res))][p]["share"])
        agg[p] = {"failing_seeds": fails, "n_seeds": len(res), "n_passing": len(sets["passing_seeds"]),
                  "coverage": cov,
                  "share_error": {c: pct([res[s][p]["share"][c]["error"] for s in res]) for c in chans},
                  "n_inside_all24_per_seed": {s: res[s][p]["n_inside_all24"] for s in res},
                  "max_rhat_max": max(r[p]["diagnostics"]["max_rhat"] for r in res.values()),
                  "min_ess_bulk_min": min(r[p]["diagnostics"]["min_ess_bulk"] for r in res.values()),
                  "min_ess_tail_min": min(r[p]["diagnostics"]["min_ess_tail"] for r in res.values()),
                  "divergences_by_seed": {s: r[p]["diagnostics"]["divergences"] for s, r in res.items()}}
    chans = list(agg["A"]["share_error"])
    agg["B_minus_A"] = {
        "n_inside_all24": pct([res[s]["B"]["n_inside_all24"] - res[s]["A"]["n_inside_all24"] for s in res]),
        "abs_share_error": {c: pct([abs(res[s]["B"]["share"][c]["error"]) - abs(res[s]["A"]["share"][c]["error"]) for s in res])
                            for c in chans},
        "per_seed_n_inside_all24_diff": {s: res[s]["B"]["n_inside_all24"] - res[s]["A"]["n_inside_all24"] for s in res}}
    return agg


def plot(runs: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    last = list(runs.values())[-1]
    chans = list(last["aggregate"]["A"]["share_error"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    for i, p in enumerate("AB"):
        v = [last["aggregate"][p]["coverage"]["all_seeds"][g]["coverage"] for g in GROUPS]
        ax.bar(np.arange(len(GROUPS)) + 0.4 * i, v, 0.4, label=f"set {p}")
    ax.axhline(0.94, color="k", ls="--"); ax.set_xticks(np.arange(len(GROUPS)) + 0.2, list(GROUPS), rotation=60, ha="right")
    ax.set(ylabel="empirical coverage of 94% HDI", title="Coverage by group, all 20 seeds"); ax.legend()
    ax = axes[1]
    res = last["per_seed"]
    for i, p in enumerate("AB"):
        for j, c in enumerate(chans):
            e = [res[s][p]["share"][c]["error"] for s in res]
            ax.boxplot(e, positions=[j + 0.35 * i], widths=0.3, showfliers=True,
                       boxprops={"color": f"C{i}"}, medianprops={"color": f"C{i}"})
    ax.axhline(0, color="k", ls="--"); ax.set_xticks(np.arange(len(chans)) + 0.17, chans)
    ax.set(ylabel="post mean - true share of media contribution", title="Share error per channel (blue A, orange B)")
    fig.tight_layout(); path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(path, dpi=120); plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 21)))
    p.add_argument("--sampler-seed", type=int, default=42)
    p.add_argument("--cores", type=int, default=2)
    p.add_argument("--out", default=str(F.ROOT / "results" / "mmm_recovery_study.json"))
    p.add_argument("--plot", default=str(F.ROOT / "results" / "plots" / "phase2_recovery_study.png"))
    a = p.parse_args()
    runs = {}
    for ta in (0.9, 0.95):
        t0 = time.time()
        res = run(a.seeds, ta, a.sampler_seed, a.cores)
        agg = aggregate(res)
        runs[f"target_accept_{ta}"] = {"per_seed": res, "aggregate": agg, "wall_time_seconds": round(time.time() - t0, 1)}
        if not (agg["A"]["failing_seeds"] or agg["B"]["failing_seeds"]):
            break
    out = {"note": ("True parameters are identical across seeds (module constants in simulate.py); seeds vary "
                    "spend, price and noise only. Seeds 1-8 were seen in a red-team pilot. Well-specified, "
                    "low-noise synthetic best case. No seed dropped."),
           "seeds": a.seeds, "sampler": {"chains": 4, "tune": 1500, "draws": 1000, "random_seed": a.sampler_seed},
           "gates": E.LIMITS, "rerun_at_0.95_triggered": len(runs) > 1, "runs": runs}
    Path(a.out).write_text(json.dumps(out, indent=2))
    plot(runs, Path(a.plot))


if __name__ == "__main__":
    main()
