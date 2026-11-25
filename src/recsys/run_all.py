"""Phase 6 end to end: baselines, BPR with the FIXED val-selected config, metrics JSON, table, per-user arrays.

Run: .venv/bin/python -m src.recsys.run_all            (reuses the saved tuning result, no Optuna)
     .venv/bin/python -m src.recsys.run_all --retune   (reruns Optuna; not used in fix round 1)
     .venv/bin/python -m src.recsys.run_all --out-dir DIR   (writes metrics, table, per_user/, bpr_*.npy and
         bpr_top10_test_final.parquet under DIR instead of results/; default writes results/ + results/models/recsys/)
Windows: tune/validation = fit train -> val (selection-biased for BPR and W);
         secondary = fit train -> test; FINAL = fit trainval -> test_final (never used to decide).
"""
import json
import sys
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from .baselines import W_GRID_DAYS, MostPopular, RecentlyPopular
from .bpr import fit_bpr
from .data import ROOT, Protocol
from .pseudonym import pseudonyms
from .evaluate import paired_bootstrap, per_user_metrics, recommend, summarize
from .export_top10 import build_top10
from .tune import SEED, TRIAL_CAP_S, run_tuning

RES = ROOT / "results"
MODEL_DIR = RES / "models/recsys"
PU_DIR = MODEL_DIR / "per_user"
OUT_RES, OUT_MODEL = RES, MODEL_DIR
ROBUST_SEEDS = (1, 2)
METRICS = ("ndcg", "recall", "hitrate")
MKEYS = ("recall@10", "ndcg@10", "hitrate@10", "coverage@10")
PRIMARY = "RecentlyPopular(W=90d)"
WINDOWS = {"validation_train_to_val": "tune", "secondary_train_to_test": "secondary",
           "final_trainval_to_test_final": "final"}
TITLES = {"final_trainval_to_test_final": "FINAL: fit trainval, evaluate test_final",
          "validation_train_to_val": "Tuning window: fit train, evaluate val (selection-biased for BPR and W)",
          "secondary_train_to_test": "Secondary: fit train, evaluate test"}


def set_out_dir(path):
    """Redirect every output (metrics, table, per_user, embeddings, top-10) to `path`."""
    global OUT_RES, OUT_MODEL, PU_DIR
    OUT_RES = OUT_MODEL = path
    PU_DIR = path / "per_user"


def save_final_bpr(model, proto):
    """Save the seed-0 final-window BPR embeddings/bias and the dashboard top-10 parquet."""
    OUT_MODEL.mkdir(parents=True, exist_ok=True)
    arrs = {"user_emb": model.U, "item_emb": model.I, "item_bias": model.b}
    arrs = {n: p.detach().cpu().numpy() for n, p in arrs.items()}
    for n, a in arrs.items():
        np.save(OUT_MODEL / f"bpr_{n}.npy", a)
    build_top10(proto, arrs["user_emb"], arrs["item_emb"], arrs["item_bias"]).to_parquet(OUT_MODEL / "bpr_top10_test_final.parquet", index=False)


def eval_model(score_fn, proto):
    tk = recommend(score_fn, proto.eval_users, proto)
    pu = per_user_metrics(tk, proto.eval_users, proto.target_keys, proto.n_items)
    return summarize(tk, proto.eval_users, proto.target_keys, proto.n_items), pu


def save_per_user(pname, label, proto, pu):
    PU_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"user": proto.eval_users, "user_id": pseudonyms(proto.eval_users), **pu})
    df.to_parquet(PU_DIR / f"{pname}__{label}.parquet", index=False)


def tuning_block(tune):
    """Reuse the saved tuning result (no Optuna rerun) or rerun it."""
    if "--retune" in sys.argv:
        raise SystemExit("--retune disabled in fix round 1 (decision: no re-tuning)")
    old = json.loads((RES / "recsys_metrics.json").read_text())
    trials = pd.read_csv(RES / "recsys_optuna_trials.csv")
    capped = trials.loc[trials["user_attrs_fit_seconds"] >= TRIAL_CAP_S - 3, "number"].tolist()
    optuna = dict(old["optuna"]); optuna.update(
        trial_cap_s=TRIAL_CAP_S, n_trials_hit_cap=len(capped), trials_hit_cap=capped,
        limitations=["best lr 0.001136 is at the lower edge of the search range [1e-3, 5e-2]",
                     f"per-trial {TRIAL_CAP_S} s wall cap truncated {len(capped)} trials {capped}; "
                     "tuning depends on CPU speed",
                     "search space and config kept (selected on val before test was seen); not widened post hoc"])
    return old["bpr_hyperparameters"], old["recently_popular_val_ndcg@10_by_W"], old["recently_popular_W_days"], \
        old["bpr_val_ndcg@10_at_best"], optuna


def main():
    t_all = time.time()
    if "--out-dir" in sys.argv:
        i = sys.argv.index("--out-dir")
        if i + 1 >= len(sys.argv):
            sys.exit("error: --out-dir needs a directory argument")
        set_out_dir(Path(sys.argv[i + 1]))
        OUT_RES.mkdir(parents=True, exist_ok=True)
    protos = {k: Protocol(v) for k, v in WINDOWS.items()}
    hp, w_val, best_w, val_best, optuna = tuning_block(protos["validation_train_to_val"])
    assert best_w == 90 and PRIMARY == f"RecentlyPopular(W={best_w}d)"
    fit_args = dict(dim=hp["dim"], lr=hp["lr"], reg=hp["reg"], n_neg=hp["n_neg"], max_epochs=hp["epochs"])
    out = {"seed": SEED, "bpr_hyperparameters": hp, "bpr_val_ndcg@10_at_best": val_best,
           "recently_popular_W_days": best_w, "recently_popular_val_ndcg@10_by_W": w_val, "optuna": optuna,
           "device": "cpu", "paired_bootstrap": {"n_boot": 2000, "seed": 12345, "ci": "95% percentile"},
           "protocols": {}}
    bpr_train = None  # train-fit BPR (seed 0) is shared by the validation and secondary windows
    for pname, proto in protos.items():
        pu_all, res = {}, {"label": TITLES[pname], "fit_users": proto.n_users, "fit_items": proto.n_items,
                           "n_fit_interactions": int(len(proto.fit)), "models": {}, "w_sensitivity": {}}
        pu_all["MostPopular"] = eval_model(MostPopular(proto), proto)
        for w in W_GRID_DAYS:
            m, pu = eval_model(RecentlyPopular(proto, w), proto)
            pu_all[f"RecentlyPopular(W={w}d)"] = (m, pu)
            res["w_sensitivity"][str(w)] = {k: m[k].get("mean", m[k].get("point")) for k in MKEYS}
        if proto.name in ("tune", "secondary") and bpr_train is not None:
            model = bpr_train
        else:
            model, info = fit_bpr(proto, seed=SEED, **fit_args)
            if proto.name == "tune":
                bpr_train = model
        with torch.no_grad():
            pu_all["BPR-MF"] = eval_model(model.scores, proto)
        if pname.startswith("final"):
            save_final_bpr(model, proto)
        for name in ("MostPopular", PRIMARY, "BPR-MF"):
            res["models"][name] = {"metrics": pu_all[name][0]}
        res["models"]["BPR-MF"].update(hyperparameters=hp, seed=SEED, fixed_epochs=hp["epochs"])
        if pname.startswith("final"):
            seeds = {"0": pu_all["BPR-MF"]}
            for s in ROBUST_SEEDS:
                mdl, _ = fit_bpr(proto, seed=s, **fit_args)
                with torch.no_grad():
                    seeds[str(s)] = eval_model(mdl.scores, proto)
                pu_all[f"BPR-MF_seed{s}"] = seeds[str(s)]
            per = {s: {k: v[0][k].get("mean", v[0][k].get("point")) for k in MKEYS} for s, v in sorted(seeds.items())}
            agg = {}
            for k in MKEYS:
                a = np.array([per[s][k] for s in per])
                agg[k] = {"mean": float(a.mean()), "min": float(a.min()), "max": float(a.max())}
            res["models"]["BPR-MF"]["seed_robustness"] = {"seeds": list(per), "per_seed_means": per,
                                                          "mean_min_max": agg, "n_seeds": len(per)}
        # per-user arrays
        for label, (_, pu) in pu_all.items():
            save_per_user(pname, label, proto, pu)
        # paired differences (seed-0 BPR)
        bpr = pu_all["BPR-MF"][1]
        def pair(a, b):
            return {m: paired_bootstrap(a[m], b[m]) for m in METRICS}
        res["paired_bpr_minus"] = {"MostPopular": pair(bpr, pu_all["MostPopular"][1]),
                                   PRIMARY: pair(bpr, pu_all[PRIMARY][1])}
        if pname.startswith("final"):
            res["paired_bpr_seeds_1_2_minus"] = {
                s: {"MostPopular": pair(pu_all[f"BPR-MF_seed{s}"][1], pu_all["MostPopular"][1]),
                    PRIMARY: pair(pu_all[f"BPR-MF_seed{s}"][1], pu_all[PRIMARY][1])} for s in map(str, ROBUST_SEEDS)}
            hind = max(W_GRID_DAYS, key=lambda w: res["w_sensitivity"][str(w)]["ndcg@10"])
            res["post_hoc_best_W_in_hindsight"] = {
                "W_days": hind, "note": "post-hoc sensitivity check on the test window, NOT a selection",
                "paired_bpr_minus": pair(bpr, pu_all[f"RecentlyPopular(W={hind}d)"][1])}
        out["protocols"][pname] = res
    out["total_seconds"] = time.time() - t_all
    (OUT_RES / "recsys_metrics.json").write_text(json.dumps(out, indent=2))
    (OUT_RES / "recsys_table.md").write_text(make_table(out))
    print(make_table(out)); print("total s", out["total_seconds"])


def fmt(x):
    return f"{x['mean']:.4f} [{x['ci95'][0]:.4f}, {x['ci95'][1]:.4f}]"


def fmt_cov(x):
    return f"{x['point']:.4f} (point)"


def fmt_pair(p):
    return f"{p['mean_diff']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}]"


def make_table(out):
    """Markdown tables, every number read from the metrics JSON dict `out`."""
    L = []
    order = ["final_trainval_to_test_final", "validation_train_to_val", "secondary_train_to_test"]
    for pname in order:
        res = out["protocols"][pname]
        n = next(iter(res["models"].values()))["metrics"]["n_users"]
        L += [f"### {res['label']} (n = {n} users; mean [95% percentile bootstrap CI, 1000 resamples])", "",
              "| Model | Recall@10 | NDCG@10 | HitRate@10 | Coverage@10 |", "|---|---|---|---|---|"]
        for name, r in res["models"].items():
            m = r["metrics"]
            L.append(f"| {name} | {fmt(m['recall@10'])} | {fmt(m['ndcg@10'])} | {fmt(m['hitrate@10'])} | {fmt_cov(m['coverage@10'])} |")
        if pname.startswith("final"):
            sr = res["models"]["BPR-MF"]["seed_robustness"]
            a = sr["mean_min_max"]
            cell = lambda k: f"{a[k]['mean']:.4f} [{a[k]['min']:.4f}, {a[k]['max']:.4f}]"
            L.append(f"| BPR-MF, mean over seeds {','.join(sr['seeds'])} [min, max] (n_seeds={sr['n_seeds']}) | "
                     f"{cell('recall@10')} | {cell('ndcg@10')} | {cell('hitrate@10')} | {cell('coverage@10')} |")
        L.append("")
    L += ["Coverage@10 is a point value (catalog-level, depends on n users); its uncertainty note is the seed spread above.", ""]
    L += ["### Paired differences, BPR-MF (seed 0) minus baseline "
          "(mean per-user difference [95% percentile CI, 2000 paired bootstrap resamples]; wins/losses)", "",
          "| Window | n | Baseline | dNDCG@10 | dRecall@10 | dHitRate@10 | wins/losses (NDCG) |", "|---|---|---|---|---|---|---|"]
    for pname in order:
        for base, p in out["protocols"][pname]["paired_bpr_minus"].items():
            L.append(f"| {pname} | {p['ndcg']['n']} | {base} | {fmt_pair(p['ndcg'])} | {fmt_pair(p['recall'])} | "
                     f"{fmt_pair(p['hitrate'])} | {p['ndcg']['wins']}/{p['ndcg']['losses']} |")
    fin = out["protocols"]["final_trainval_to_test_final"]
    for s, d in fin["paired_bpr_seeds_1_2_minus"].items():
        for base, p in d.items():
            L.append(f"| final, BPR seed {s} | {p['ndcg']['n']} | {base} | {fmt_pair(p['ndcg'])} | {fmt_pair(p['recall'])} | "
                     f"{fmt_pair(p['hitrate'])} | {p['ndcg']['wins']}/{p['ndcg']['losses']} |")
    h = fin["post_hoc_best_W_in_hindsight"]; p = h["paired_bpr_minus"]
    L.append(f"| final, post-hoc | {p['ndcg']['n']} | RecentlyPopular(W={h['W_days']}d), best W in hindsight | "
             f"{fmt_pair(p['ndcg'])} | {fmt_pair(p['recall'])} | {fmt_pair(p['hitrate'])} | {p['ndcg']['wins']}/{p['ndcg']['losses']} |")
    L += ["", "The last row is a post-hoc sensitivity check on the test window, not a selection (W=90 was chosen on val).", ""]
    L += ["### RecentlyPopular W sensitivity (point values, NDCG@10 / Recall@10 / HitRate@10; W=90 chosen on val)", "",
          "| Window | W (days) | NDCG@10 | Recall@10 | HitRate@10 |", "|---|---|---|---|---|"]
    for pname in order:
        for w, v in out["protocols"][pname]["w_sensitivity"].items():
            L.append(f"| {pname} | {w} | {v['ndcg@10']:.4f} | {v['recall@10']:.4f} | {v['hitrate@10']:.4f} |")
    L += ["", "### Tuning limitations", ""] + [f"- {x}" for x in out["optuna"]["limitations"]] + [""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
