"""BPR 10-seed extension, final window only (fit trainval -> test_final), frozen config.

Run: .venv/bin/python -m src.recsys.seeds10 --seeds 0 1 2     (writes per-user parquet, checks vs existing)
     .venv/bin/python -m src.recsys.seeds10 --seeds 3 4 5 6 7 8 9
     .venv/bin/python -m src.recsys.seeds10 --summary          (writes results/recsys_seeds10_bpr.json)
Re-tuned BPR (new files only, never overwrites):
     ... --seeds 0 1 ... 9 --config <bpr_retune_best_config.json> --tag retuned
     ... --summary --tag retuned                               (writes results/recsys_seeds10_bpr_retuned.json)
"""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .baselines import MostPopular, RecentlyPopular
from .bpr import fit_bpr
from .data import ROOT, Protocol
from .pseudonym import pseudonyms
from .run_all import METRICS, PU_DIR, eval_model
from . import run_all

WINDOW = "final_trainval_to_test_final"
OUT = ROOT / "results/models/recsys/per_user_seeds10"
RT = OUT / "runtimes.json"


def rt_path(tag=None):
    return RT if tag is None else OUT / f"runtimes_{tag}.json"


def label(s, tag=None):
    return f"BPR-MF_seed{s}" if tag is None else f"BPR-MF-{tag}_seed{s}"


def save(proto, label, pu):
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"user": proto.eval_users, "user_id": pseudonyms(proto.eval_users), **pu}).to_parquet(
        OUT / f"{label}.parquet", index=False)


def existing_path(s):
    return PU_DIR / (f"{WINDOW}__BPR-MF.parquet" if s == 0 else f"{WINDOW}__BPR-MF_seed{s}.parquet")


def compare(s):
    new, old = pd.read_parquet(OUT / f"BPR-MF_seed{s}.parquet"), pd.read_parquet(existing_path(s))
    eq = new.equals(old)
    arr = {m: bool(np.array_equal(new[m].to_numpy(), old[m].to_numpy())) for m in METRICS}
    diff = max(float(np.abs(new[m].to_numpy() - old[m].to_numpy()).max()) for m in METRICS)
    return {"seed": s, "df_equals": eq, "array_equal": arr, "max_abs_diff": diff}


def hp_args(config=None):
    if config is not None:  # re-tuned config: final epochs rule is stored in the file
        c = json.loads(Path(config).read_text())
        hp = dict(c["hyperparameters"], epochs=c["final_epochs"])
        return hp, dict(dim=hp["dim"], lr=hp["lr"], reg=hp["reg"], n_neg=hp["n_neg"], max_epochs=hp["epochs"])
    hp = json.loads((ROOT / "results/recsys_metrics.json").read_text())["bpr_hyperparameters"]
    return hp, dict(dim=hp["dim"], lr=hp["lr"], reg=hp["reg"], n_neg=hp["n_neg"], max_epochs=hp["epochs"])


def run(seeds, config=None, tag=None):
    if tag is not None:  # never overwrite existing files
        clash = [label(s, tag) for s in seeds if (OUT / f"{label(s, tag)}.parquet").exists()]
        if clash:
            sys.exit(f"STOP: would overwrite {clash}")
    proto = Protocol(run_all.WINDOWS[WINDOW])
    _, fa = hp_args(config)
    RT = rt_path(tag)
    rt = json.loads(RT.read_text()) if RT.exists() else {}
    if not (OUT / "MostPopular.parquet").exists():
        save(proto, "MostPopular", eval_model(MostPopular(proto), proto)[1])
        save(proto, "RecentlyPopular(W=90d)", eval_model(RecentlyPopular(proto, 90), proto)[1])
    for s in seeds:
        t = time.time()
        model, _ = fit_bpr(proto, seed=s, **fa)
        with torch.no_grad():
            _, pu = eval_model(model.scores, proto)
        save(proto, label(s, tag), pu)
        rt[str(s)] = time.time() - t
        RT.write_text(json.dumps(rt, indent=2))
        print("seed", s, f"{rt[str(s)]:.1f}s", flush=True)
        if tag is None and s in (0, 1, 2):
            c = compare(s)
            print("REPRO", c, flush=True)
            if not (c["df_equals"] and all(c["array_equal"].values())):
                sys.exit(f"STOP: seed {s} differs, max abs diff {c['max_abs_diff']}")


def summary(config=None, tag=None):
    hp, fa = hp_args(config)
    out_json = ROOT / ("results/recsys_seeds10_bpr.json" if tag is None else f"results/recsys_seeds10_bpr_{tag}.json")
    if tag is not None and out_json.exists():
        sys.exit(f"STOP: {out_json} exists")
    per, n = {}, None
    for s in range(10):
        df = pd.read_parquet(OUT / f"{label(s, tag)}.parquet")
        n = len(df)
        per[str(s)] = {m: float(df[m].mean()) for m in METRICS}
    def agg(keys):
        r = {}
        for m in METRICS:
            a = np.array([per[k][m] for k in keys])
            r[m] = {"mean": float(a.mean()), "sd_ddof1": float(a.std(ddof=1)), "min": float(a.min()), "max": float(a.max())}
        return r
    out = {"window": WINDOW, "k": 10, "n_seeds": 10, "n_users": n, "per_seed_means": per,
           "all_seeds_0_9": agg([str(s) for s in range(10)]),
           "sensitivity_seeds_1_9": {"n_seeds": 9, **agg([str(s) for s in range(1, 10)])},
           "reproduction_check": [compare(s) for s in (0, 1, 2)] if tag is None else None,
           "runtime_seconds_per_seed": json.loads(rt_path(tag).read_text()),
           "config_used": {"bpr_hyperparameters": hp, "fit_bpr_args": fa},
           "machine": {"platform": platform.platform(), "processor": platform.processor(), "device": "cpu",
                       "torch": torch.__version__, "python": platform.python_version()},
           "per_user_dir": str(OUT.relative_to(ROOT))}
    out_json.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("all_seeds_0_9", "sensitivity_seeds_1_9")}, indent=2))


def parse(argv):
    """-> (seeds or None, config, tag). Seeds are the ints after --seeds, up to the next flag."""
    def val(flag):
        return argv[argv.index(flag) + 1] if flag in argv else None
    seeds = None
    if "--seeds" in argv:
        seeds, i = [], argv.index("--seeds") + 1
        while i < len(argv) and not argv[i].startswith("--"):
            seeds.append(int(argv[i])); i += 1
    config, tag = val("--config"), val("--tag")
    if (config is None) != (tag is None):
        sys.exit("error: --config and --tag go together")
    return seeds, config, tag


if __name__ == "__main__":
    seeds, config, tag = parse(sys.argv)
    if "--summary" in sys.argv:
        summary(config, tag)
    else:
        run(seeds, config, tag)
