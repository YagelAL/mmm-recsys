"""Run SASRec with a frozen best-config JSON: final window (seeds list) + tune/secondary windows (seed 0).

.venv/bin/python -m src.recsys.sasrec_run --config sasrec_best_config.json --out-dir DIR --seeds 0 1 2 ...
Writes DIR/per_user_seeds10/SASRec_<window>_seed<s>.parquet (user, user_id, recall, ndcg, hitrate)
and DIR/sasrec_run_metrics/SASRec_<window>_seed<s>.json. The train-fit model (seed 0) is shared by the
tune and secondary windows, as for BPR (same fit set and vocabulary).
"""
import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
import torch

from .data import Protocol
from .pseudonym import pseudonyms
from .evaluate import per_user_metrics, recommend, summarize
from .sasrec import fit, make_score_fn, pick_device, subsample_protocol


def evaluate_run(model, proto, device):
    tk = recommend(make_score_fn(model, proto, device), proto.eval_users, proto)
    pu = per_user_metrics(tk, proto.eval_users, proto.target_keys, proto.n_items)
    return summarize(tk, proto.eval_users, proto.target_keys, proto.n_items), pu


def save(out_dir, window, seed, proto, pu, metrics, meta):
    (out_dir / "per_user_seeds10").mkdir(parents=True, exist_ok=True)
    (out_dir / "sasrec_run_metrics").mkdir(parents=True, exist_ok=True)
    stem = f"SASRec_{window}_seed{seed}"
    pd.DataFrame({"user": proto.eval_users, "user_id": pseudonyms(proto.eval_users), **pu}) \
        .to_parquet(out_dir / "per_user_seeds10" / f"{stem}.parquet", index=False)
    (out_dir / "sasrec_run_metrics" / f"{stem}.json").write_text(json.dumps({**meta, "metrics": metrics}, indent=2))


def env_meta(device):
    return {"device": str(device), "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}


def run_one(train_proto, eval_protos, hp, epochs, seed, device, out_dir, debug):
    t0 = time.time()
    model, info = fit(train_proto, hp, seed, device, epochs)
    fit_s = info["fit_seconds"]
    for name, p in eval_protos.items():
        metrics, pu = evaluate_run(model, p, device)
        meta = {"window": name, "seed": seed, "hyperparameters": hp, "epochs": epochs, "fit_seconds": fit_s,
                "total_seconds": time.time() - t0, "n_users": int(len(p.eval_users)), "debug": debug,
                **env_meta(device)}
        save(out_dir, name, seed, p, pu, metrics, meta)
        print(f"{name} seed {seed}: ndcg@10 {metrics['ndcg@10']['mean']:.5f} (fit {fit_s:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], help="final-window seeds")
    ap.add_argument("--no-aux-windows", action="store_true", help="skip tune/secondary (seed 0)")
    ap.add_argument("--debug-epochs", type=int, default=None, help="DEBUG ONLY: override frozen epochs")
    ap.add_argument("--max-users", type=int, default=None, help="DEBUG ONLY: subsample users")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    hp, epochs, out_dir = cfg["hyperparameters"], cfg["final_epochs"], Path(a.out_dir)
    debug = bool(a.debug_epochs or a.max_users)
    epochs = a.debug_epochs or epochs
    device = pick_device()
    prep = (lambda p: subsample_protocol(p, a.max_users)) if a.max_users else (lambda p: p)
    final = prep(Protocol("final"))
    for s in a.seeds:
        run_one(final, {"final": final}, hp, epochs, s, device, out_dir, debug)
    if not a.no_aux_windows:
        tune, sec = prep(Protocol("tune")), prep(Protocol("secondary"))
        run_one(tune, {"tune": tune, "secondary": sec}, hp, epochs, 0, device, out_dir, debug)


if __name__ == "__main__":
    main()
