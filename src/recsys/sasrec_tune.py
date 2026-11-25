"""Optuna TPE (seed 0, 30 trials) search for SASRec: fit on train, score val NDCG@10. Tuning protocol ONLY.

.venv/bin/python -m src.recsys.sasrec_tune --db DIR/sasrec_optuna.db --out-dir DIR
Resumable: re-running with the same --db continues the same study until n_trials are finished.
Writes sasrec_optuna_trials.csv and sasrec_best_config.json (final_epochs = best epoch, floored at 5).
"""
import argparse
import json
from pathlib import Path

import optuna
import torch

from .data import Protocol
from .sasrec import fit, pick_device, subsample_protocol

SEED, N_TRIALS, MAX_EPOCHS, PATIENCE, WALL_CAP_S, MIN_FINAL_EPOCHS = 0, 30, 100, 5, 20 * 60, 5


def suggest(trial):
    return dict(hidden=trial.suggest_categorical("hidden", [64, 128]),
                layers=trial.suggest_categorical("layers", [1, 2, 3]),
                heads=trial.suggest_categorical("heads", [1, 2]),
                dropout=trial.suggest_float("dropout", 0.1, 0.5),
                lr=trial.suggest_float("lr", 3e-4, 5e-3, log=True),
                weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
                max_len=trial.suggest_categorical("max_len", [20, 50]))


def run_tuning(proto, db, n_trials, device, max_epochs=MAX_EPOCHS, patience=PATIENCE, wall_cap_s=WALL_CAP_S):
    assert proto.name == "tune", "SASRec tuning may only use the 'tune' protocol (train -> val)"

    sampler_seed = SEED

    def objective(trial):
        trial.set_user_attr("sampler_seed", sampler_seed)
        _, info = fit(proto, suggest(trial), SEED, device, max_epochs, val_proto=proto,
                      patience=patience, wall_cap_s=wall_cap_s)
        for k in ("best_epoch", "epochs_run", "fit_seconds", "hit_wall_cap"):
            trial.set_user_attr(k, info[k])
        return info["val_ndcg"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(study_name="sasrec_tune", storage=f"sqlite:///{db}", direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED), load_if_exists=True)
    done = sum(t.state.is_finished() for t in study.trials)
    if done:  # the sampler RNG is not stored: reseed on resume, else it replays the first trials' random draws
        sampler_seed = SEED + done
        study.sampler = optuna.samplers.TPESampler(seed=sampler_seed)
        log = study.user_attrs.get("resume_log", []) + [{"n_finished_at_resume": done, "reseed": sampler_seed}]
        study.set_user_attr("resume_log", log)
    if n_trials > done:
        study.optimize(objective, n_trials=n_trials - done)
    return study


def write_outputs(study, out_dir, n_users_note, max_epochs=MAX_EPOCHS, wall_cap_s=WALL_CAP_S):
    out_dir.mkdir(parents=True, exist_ok=True)
    df = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs", "state"))
    df.to_csv(out_dir / "sasrec_optuna_trials.csv", index=False)
    b = study.best_trial
    resume_log = study.user_attrs.get("resume_log", [])
    cfg = {"hyperparameters": {**b.params, "batch_size": 256}, "best_trial": b.number, "val_ndcg@10": b.value,
           "best_epoch": b.user_attrs["best_epoch"],
           "final_epochs": max(b.user_attrs["best_epoch"], MIN_FINAL_EPOCHS),
           "best_trial_hit_wall_cap": b.user_attrs["hit_wall_cap"],
           "trials_hit_wall_cap": [t.number for t in study.trials if t.user_attrs.get("hit_wall_cap")],
           "n_trials": sum(t.state.is_finished() for t in study.trials),
           "n_stale_running_trials": sum(not t.state.is_finished() for t in study.trials),
           "resumed": bool(resume_log), "resume_log": resume_log, "tuning_seed": SEED, "epoch_cap": max_epochs, "patience": PATIENCE,
           "wall_cap_s": wall_cap_s, "protocol": "tune (fit train, eval val)", "note": n_users_note}
    (out_dir / "sasrec_best_config.json").write_text(json.dumps(cfg, indent=2))
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True, help="sqlite file for the Optuna study (resumable)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-trials", type=int, default=N_TRIALS)
    ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--wall-cap-s", type=float, default=WALL_CAP_S)
    ap.add_argument("--max-users", type=int, default=None, help="DEBUG ONLY: subsample users (never for real runs)")
    a = ap.parse_args()
    proto = Protocol("tune")
    note = "full users"
    if a.max_users:
        proto, note = subsample_protocol(proto, a.max_users), f"DEBUG ONLY: subsampled to {a.max_users} users"
    device = pick_device()
    print("device", device, "torch", torch.__version__, note)
    study = run_tuning(proto, Path(a.db).resolve(), a.n_trials, device, a.max_epochs, wall_cap_s=a.wall_cap_s)
    print(json.dumps(write_outputs(study, Path(a.out_dir), note, a.max_epochs, a.wall_cap_s), indent=2))


if __name__ == "__main__":
    main()
