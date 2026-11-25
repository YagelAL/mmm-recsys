"""Optuna (TPE, fixed seed) search for BPR hyperparameters: fit on train, score val NDCG@10."""
import optuna

from .bpr import fit_bpr

SEED = 0
N_TRIALS = 30
TRIAL_CAP_S = 75


def run_tuning(tune_proto, n_trials=N_TRIALS, seed=SEED, trial_cap=TRIAL_CAP_S):
    def objective(trial):
        p = dict(dim=trial.suggest_categorical("dim", [32, 64, 128]),
                 lr=trial.suggest_float("lr", 1e-3, 5e-2, log=True),
                 reg=trial.suggest_float("reg", 1e-5, 1e-1, log=True),
                 n_neg=trial.suggest_categorical("n_neg", [1, 2, 4]),
                 max_epochs=trial.suggest_int("max_epochs", 20, 80, step=10))
        _, info = fit_bpr(tune_proto, seed=seed, val_proto=tune_proto, time_cap=trial_cap, **p)
        trial.set_user_attr("best_epoch", info["best_epoch"])
        trial.set_user_attr("fit_seconds", info["fit_seconds"])
        return info["val_ndcg"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return study
