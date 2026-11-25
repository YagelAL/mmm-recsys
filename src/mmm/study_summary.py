"""Post-hoc summary of results/mmm_recovery_study.json (Phase 2 fix 2). No refits.

Writes results/mmm_recovery_summary.json and results/plots/phase2_per_quantity_coverage.png.
Per-quantity coverage, bootstrap CI of the median share error, realized/planted noise ratio,
|share error| B-A medians, scaled-truth variation across seeds.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "results" / "mmm_recovery_study.json"
OUT = ROOT / "results" / "mmm_recovery_summary.json"
PLOT = ROOT / "results" / "plots" / "phase2_per_quantity_coverage.png"
PLANTED_SIGMA = 2500.0


def failing(per_seed, p):
    return [s for s, r in per_seed.items() if not r[p]["diagnostics"]["passes"]]


def coverage_table(per_seed):
    """{p: {quantity: {all: {k, n, coverage}, passing: {...}}}} plus the lowest-coverage quantity."""
    out = {}
    for p in ("A", "B"):
        bad = set(failing(per_seed, p))
        qs = list(next(iter(per_seed.values()))[p]["inside"])
        tab = {}
        for q in qs:
            cell = {}
            for name, ss in (("all", list(per_seed)), ("passing", [s for s in per_seed if s not in bad])):
                f = [bool(per_seed[s][p]["inside"][q]) for s in ss]
                cell[name] = {"k": int(sum(f)), "n": len(f), "coverage": float(np.mean(f)) if f else None}
            tab[q] = cell
        low = min(tab, key=lambda q: (tab[q]["all"]["coverage"], q))
        out[p] = {"quantities": tab, "lowest_all": {"quantity": low, **tab[low]["all"]}}
    return out


def bootstrap_median(a, n_boot=2000, seed=0):
    a = np.asarray(a, float)
    rng = np.random.default_rng(seed)
    med = np.median(a[rng.integers(0, a.size, size=(n_boot, a.size))], axis=1)
    return {"median": float(np.median(a)), "ci95": [float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5))],
            "n_positive": int((a > 0).sum()), "n": int(a.size), "n_boot": n_boot}


def share_bias(per_seed, n_boot=2000, seed=0):
    chans = list(next(iter(per_seed.values()))["A"]["share"])
    return {p: {c: bootstrap_median([r[p]["share"][c]["error"] for r in per_seed.values()], n_boot, seed)
                for c in chans} for p in ("A", "B")}


def abs_share_diff(per_seed):
    chans = list(next(iter(per_seed.values()))["A"]["share"])
    return {c: float(np.median([abs(r["B"]["share"][c]["error"]) - abs(r["A"]["share"][c]["error"])
                                for r in per_seed.values()])) for c in chans}


def noise_ratio(per_seed, sims):
    """sims: {seed_str: truth dict with realized_noise_sd and target_scale_T}. Ratio + sigma inside-HDI flag (planted)."""
    rows = {}
    for s, r in per_seed.items():
        if s in sims:
            rows[s] = {"realized_over_planted": sims[s]["realized_noise_sd"] / PLANTED_SIGMA,
                       "sigma_inside_hdi_planted": {p: bool(r[p]["inside"]["sigma"]) for p in ("A", "B")}}
    miss = {p: [s for s, v in rows.items() if not v["sigma_inside_hdi_planted"][p]] for p in ("A", "B")}
    return {"per_seed": rows, "sigma_misses": miss,
            "note": ("Per-seed JSON stores only the inside flag against the PLANTED sigma, not the posterior HDI of sigma "
                     "or the realized-noise flag. Coverage against realized noise is not computable without a refit; "
                     "only the realized/planted ratio is reported.")}


def target_scale(sims):
    T = np.array([v["target_scale_T"] for v in sims.values()], float)
    return {"T_min": float(T.min()), "T_max": float(T.max()), "relative_range_pm": float((T.max() - T.min()) / (T.max() + T.min())),
            "note": "Planted raw-unit parameters are identical across seeds. Scaled truths (beta, intercept, gammas, sigma) are raw/T and vary with T (about +-9%). alpha and lam are identical."}


def summarize(study, sims):
    runs = {}
    for name, run in study["runs"].items():
        ps = run["per_seed"]
        runs[name] = {"coverage": coverage_table(ps), "share_bias_bootstrap": share_bias(ps),
                      "abs_share_error_B_minus_A_median": abs_share_diff(ps),
                      "failing_seeds": {p: failing(ps, p) for p in ("A", "B")}}
    final = list(study["runs"])[-1]
    return {"source": "results/mmm_recovery_study.json", "final_run": final, "runs": runs,
            "noise": noise_ratio(study["runs"][final]["per_seed"], sims), "target_scale": target_scale(sims)}


def plot(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cov = summary["runs"][summary["final_run"]]["coverage"]
    qs = list(cov["A"]["quantities"])
    x = np.arange(len(qs))
    fig, ax = plt.subplots(figsize=(13, 5))
    for i, p in enumerate("AB"):
        v = [cov[p]["quantities"][q]["all"]["coverage"] for q in qs]
        ax.bar(x + 0.4 * i - 0.2, v, 0.4, label=f"set {p}")
        for xi, q in zip(x, qs):
            c = cov[p]["quantities"][q]["all"]
            ax.text(xi + 0.4 * i - 0.2, c["coverage"] + 0.01, f'{c["k"]}/{c["n"]}', ha="center", fontsize=6, rotation=90)
    ax.axhline(0.94, color="k", ls="--", label="0.94 nominal")
    ax.set_xticks(x, qs, rotation=70, ha="right"); ax.set_ylim(0, 1.12)
    ax.set(ylabel="coverage of 94% HDI (k/n seeds)", title="Per-quantity coverage, " + summary["final_run"] + ", all seeds")
    ax.legend(loc="lower right"); fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    from src.mmm.simulate import simulate
    study = json.loads(STUDY.read_text())
    sims = {str(s): simulate(s)[1] for s in study["seeds"]}
    summary = summarize(study, sims)
    OUT.write_text(json.dumps(summary, indent=2))
    plot(summary, PLOT)


if __name__ == "__main__":
    main()
