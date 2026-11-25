"""Fair BPR re-tune (decision 2026-11-25): Optuna TPE (seed 0, 30 trials), fit train -> val NDCG@10 only.

.venv/bin/python -m src.recsys.bpr_retune --db DIR/bpr_retune.db --out-dir DIR
Resumable: re-running with the same --db continues the same study until n_trials are finished.
Writes bpr_retune_trials.csv and bpr_retune_best_config.json. Does not touch tune.py or old results.
Final epochs rule = the original BPR pipeline: epochs = best val epoch of the best trial (fit_bpr best_epoch,
no floor); the final window then trains exactly that many epochs on train+val with no validation.
"""
import argparse
import json
from pathlib import Path

import optuna

from .bpr import EVAL_EVERY, fit_bpr
from .data import Protocol
from .sasrec import subsample_protocol

SEED, N_TRIALS, WALL_CAP_S = 0, 30, 1200
SPACE = {"dim": [32, 64, 128], "lr": {"low": 1e-4, "high": 5e-2, "log": True},
         "reg": {"low": 1e-5, "high": 1e-1, "log": True}, "n_neg": [1, 2, 4],
         "max_epochs": {"low": 20, "high": 300, "step": 20}}


def suggest(trial):
    return dict(dim=trial.suggest_categorical("dim", SPACE["dim"]),
                lr=trial.suggest_float("lr", 1e-4, 5e-2, log=True),
                reg=trial.suggest_float("reg", 1e-5, 1e-1, log=True),
                n_neg=trial.suggest_categorical("n_neg", SPACE["n_neg"]),
                max_epochs=trial.suggest_int("max_epochs", 20, 300, step=20))


def run_tuning(proto, db, n_trials=N_TRIALS, wall_cap_s=WALL_CAP_S):
    assert proto.name == "tune", "BPR re-tune may only use the 'tune' protocol (train -> val)"
    sampler_seed = SEED

    def objective(trial):
        trial.set_user_attr("sampler_seed", sampler_seed)
        p = suggest(trial)
        _, info = fit_bpr(proto, seed=SEED, val_proto=proto, time_cap=wall_cap_s, **p)
        trial.set_user_attr("best_epoch", info["best_epoch"])
        trial.set_user_attr("fit_seconds", info["fit_seconds"])
        trial.set_user_attr("hit_cap", bool(info["fit_seconds"] > wall_cap_s))
        trial.set_user_attr("hit_max_epochs", bool(info["best_epoch"] >= p["max_epochs"] - EVAL_EVERY))
        return info["val_ndcg"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(study_name="bpr_retune", storage=f"sqlite:///{db}", direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED), load_if_exists=True)
    done = sum(t.state.is_finished() for t in study.trials)
    if done:  # the sampler RNG is not stored: reseed on resume (same handling as sasrec_tune)
        sampler_seed = SEED + done
        study.sampler = optuna.samplers.TPESampler(seed=sampler_seed)
        log = study.user_attrs.get("resume_log", []) + [{"n_finished_at_resume": done, "reseed": sampler_seed}]
        study.set_user_attr("resume_log", log)
    if n_trials > done:
        study.optimize(objective, n_trials=n_trials - done)
    return study


def write_outputs(study, out_dir, note, wall_cap_s=WALL_CAP_S):
    out_dir.mkdir(parents=True, exist_ok=True)
    df = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs", "state"))
    df.to_csv(out_dir / "bpr_retune_trials.csv", index=False)
    b = study.best_trial
    resume_log = study.user_attrs.get("resume_log", [])
    done = [t for t in study.trials if t.state.is_finished()]
    cfg = {"hyperparameters": dict(b.params), "best_trial": b.number, "val_ndcg@10": b.value,
           "best_epoch": b.user_attrs["best_epoch"], "final_epochs": b.user_attrs["best_epoch"],
           "final_epochs_rule": "best val epoch of the best trial (as run_all.py / tune.py: hp['epochs'] = "
                                "best_epoch, no floor); final window trains exactly that many epochs, no validation",
           "best_trial_hit_cap": b.user_attrs["hit_cap"], "best_trial_hit_max_epochs": b.user_attrs["hit_max_epochs"],
           "trials_hit_cap": [t.number for t in done if t.user_attrs.get("hit_cap")],
           "trials_hit_max_epochs": [t.number for t in done if t.user_attrs.get("hit_max_epochs")],
           "n_trials": len(done), "n_stale_running_trials": len(study.trials) - len(done),
           "resumed": bool(resume_log), "resume_log": resume_log, "tuning_seed": SEED, "wall_cap_s": wall_cap_s,
           "search_space": SPACE, "protocol": "tune (fit train, eval val); selection on validation only",
           "note": note}
    (out_dir / "bpr_retune_best_config.json").write_text(json.dumps(cfg, indent=2))
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True, help="sqlite file for the Optuna study (resumable)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-trials", type=int, default=N_TRIALS)
    ap.add_argument("--wall-cap-s", type=float, default=WALL_CAP_S)
    ap.add_argument("--max-users", type=int, default=None, help="DEBUG ONLY: subsample users (never for real runs)")
    a = ap.parse_args()
    proto, note = Protocol("tune"), "full users"
    if a.max_users:
        proto, note = subsample_protocol(proto, a.max_users), f"DEBUG ONLY: subsampled to {a.max_users} users"
    print(note, flush=True)
    study = run_tuning(proto, Path(a.db).resolve(), a.n_trials, a.wall_cap_s)
    print(json.dumps(write_outputs(study, Path(a.out_dir), note, a.wall_cap_s), indent=2))


if __name__ == "__main__":
    main()
