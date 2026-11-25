"""Aggregate the 10-seed extension (SASRec vs BPR-MF vs RecentlyPopular), final window, k=10.

Run: .venv/bin/python -m src.recsys.aggregate_seeds10
Writes results/recsys_seeds10.json and results/recsys_table_seeds10.md. All numbers computed from per-user parquets.
Two-level percentile bootstrap: each replicate resamples users (shared by both models) and, independently
per stochastic model, its seeds; statistic = mean over resampled seeds of the mean over resampled users of
the per-user metric difference. Deterministic baselines (one run) have no seed level.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
D = ROOT / "results/models/recsys/per_user_seeds10"
METRICS = ("ndcg", "recall", "hitrate")
B, BOOT_SEED, SEEDS = 2000, 12345, list(range(10))
RP = "RecentlyPopular(W=90d)"
RETUNED = "BPR-MF-retuned"  # optional: written by seeds10 --tag retuned (files BPR-MF-retuned_seed{s}.parquet)


def load_models(d=D):
    """Return users array and {model: [n_users, n_runs] per-metric dict} after checking identical user order."""
    files = {"SASRec": [f"SASRec_final_seed{s}" for s in SEEDS], "BPR-MF": [f"BPR-MF_seed{s}" for s in SEEDS],
             "MostPopular": ["MostPopular"], RP: [RP]}
    if all((d / f"{RETUNED}_seed{s}.parquet").exists() for s in SEEDS):
        files[RETUNED] = [f"{RETUNED}_seed{s}" for s in SEEDS]
    ref, out = None, {}
    for name, labels in files.items():
        dfs = [pd.read_parquet(d / f"{l}.parquet") for l in labels]
        for df in dfs:
            if ref is None:
                ref = df[["user", "user_id"]].reset_index(drop=True)
            assert df[["user", "user_id"]].reset_index(drop=True).equals(ref), f"user mismatch in {name}"
        out[name] = {m: np.stack([df[m].to_numpy() for df in dfs], axis=1) for m in METRICS}
    return ref, out


def seed_stats(a):
    per = a.mean(axis=0)
    return {"per_seed_means": [float(x) for x in per], "mean": float(per.mean()),
            "sd_ddof1": float(per.std(ddof=1)) if len(per) > 1 else None, "min": float(per.min()), "max": float(per.max())}


def two_level_diff(a, b, rng, B=B):
    """a, b: [n_users, n_seeds_a/b]. Percentile CI of mean diff a-b, resampling users and seeds."""
    n = a.shape[0]
    est = np.empty(B)
    for i in range(B):
        u = rng.integers(0, n, n)
        sa, sb = rng.integers(0, a.shape[1], a.shape[1]), rng.integers(0, b.shape[1], b.shape[1])
        est[i] = a[u][:, sa].mean() - b[u][:, sb].mean()
    lo, hi = np.percentile(est, [2.5, 97.5])
    return {"point": float(a.mean() - b.mean()), "ci95": [float(lo), float(hi)], "excludes_zero": bool(lo > 0 or hi < 0)}


def compare(models, sl, rng, rng_retuned=None):
    s = models["SASRec"]["ndcg"][:, sl]
    res = {}
    for other in ("BPR-MF", RP, RETUNED):
        if other not in models:
            continue
        r = rng_retuned if (other == RETUNED and rng_retuned is not None) else rng
        o = models[other]["ndcg"]
        o = o if other == RP else o[:, sl]
        res[f"SASRec_vs_{other}"] = {**two_level_diff(s, o, r), "n_users": s.shape[0],
                                     "n_seeds_sasrec": s.shape[1], "n_seeds_other": o.shape[1], "B": B,
                                     "metric": "ndcg@10 final window"}
    return res


def run_compares(models):
    """Primary then sensitivity compare. BPR-MF/RP share rng(BOOT_SEED); retuned has its own rng(BOOT_SEED+1)."""
    rng, rng_r = np.random.default_rng(BOOT_SEED), np.random.default_rng(BOOT_SEED + 1)
    return compare(models, slice(0, 10), rng, rng_r), compare(models, slice(1, 10), rng, rng_r)


def main():
    ref, models = load_models()
    n = len(ref)
    out = {"window": "final_trainval_to_test_final", "k": 10, "n_users": n, "n_seeds": len(SEEDS), "B": B,
           "bootstrap_seed": BOOT_SEED, "models": {m: {k: seed_stats(v[k]) for k in METRICS} for m, v in models.items()}}
    out["primary_all_seeds_0_9"], out["sensitivity_seeds_1_9"] = run_compares(models)
    out["sensitivity_seeds_1_9_n_seeds"] = 9
    (ROOT / "results/recsys_seeds10.json").write_text(json.dumps(out, indent=2))
    (ROOT / "results/recsys_table_seeds10.md").write_text(table(out))
    print(table(out))


def table(o):
    L = [f"Final window, k=10, n_users={o['n_users']}, n_seeds={o['n_seeds']} (baselines: 1 run). Seed spread = mean, SD (ddof 1), min-max over per-seed means.", "",
         "| Model | NDCG@10 mean | SD | min | max | Recall@10 mean | HitRate@10 mean |", "|---|---|---|---|---|---|---|"]
    for m, v in o["models"].items():
        n = v["ndcg"]
        sd = "-" if n["sd_ddof1"] is None else f"{n['sd_ddof1']:.5f}"
        L.append(f"| {m} | {n['mean']:.5f} | {sd} | {n['min']:.5f} | {n['max']:.5f} | {v['recall']['mean']:.5f} | {v['hitrate']['mean']:.5f} |")
    for title, key, ns in (("Primary (seeds 0-9)", "primary_all_seeds_0_9", o["n_seeds"]),
                           ("Sensitivity (SASRec and BPR seeds 1-9)", "sensitivity_seeds_1_9", 9)):
        L += ["", f"{title}: NDCG@10 difference, two-level percentile bootstrap (users and seeds), B={o['B']}, seed {o['bootstrap_seed']}.", "",
              "| Comparison | n_users | n_seeds (SASRec/other) | diff | 95% CI | excludes 0 |", "|---|---|---|---|---|---|"]
        for k, c in o[key].items():
            L.append(f"| {k} | {c['n_users']} | {c['n_seeds_sasrec']}/{c['n_seeds_other']} | {c['point']:+.5f} | [{c['ci95'][0]:+.5f}, {c['ci95'][1]:+.5f}] | {c['excludes_zero']} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
