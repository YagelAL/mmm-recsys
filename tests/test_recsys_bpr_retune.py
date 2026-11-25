"""Debug-sized checks of the BPR re-tune and the seeds10 --config/--tag path."""
import json

import pytest

from src.recsys import bpr_retune as R
from src.recsys import seeds10 as S
from src.recsys.data import Protocol
from src.recsys.sasrec import subsample_protocol


def test_search_space_and_defaults():
    import optuna
    t = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0)).ask()
    p = R.suggest(t)
    assert p["dim"] in (32, 64, 128) and 1e-4 <= p["lr"] <= 5e-2 and 1e-5 <= p["reg"] <= 1e-1
    assert p["n_neg"] in (1, 2, 4) and p["max_epochs"] in range(20, 301, 20)
    assert R.WALL_CAP_S == 1200 and R.N_TRIALS == 30 and R.SEED == 0


def test_tune_only_protocol():
    class P:
        name = "final"
    with pytest.raises(AssertionError):
        R.run_tuning(P(), "x.db")


def test_smoke_resume_and_outputs(tmp_path):
    proto = subsample_protocol(Protocol("tune"), 300)
    db = tmp_path / "b.db"
    st = R.run_tuning(proto, db, n_trials=2)
    cfg = R.write_outputs(st, tmp_path, "debug")
    assert (tmp_path / "bpr_retune_trials.csv").exists() and cfg["n_trials"] == 2
    assert cfg["final_epochs"] == cfg["best_epoch"] and "search_space" in cfg
    for t in st.trials:
        assert {"best_epoch", "fit_seconds", "hit_cap", "hit_max_epochs"} <= set(t.user_attrs)
    st2 = R.run_tuning(proto, db, n_trials=3)  # resume continues, not restarts
    assert sum(t.state.is_finished() for t in st2.trials) == 3
    assert st2.user_attrs["resume_log"][0]["n_finished_at_resume"] == 2


def test_seeds10_config_tag(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"hyperparameters": {"dim": 32, "lr": 0.01, "reg": 0.001, "n_neg": 2, "max_epochs": 100},
                               "final_epochs": 14}))
    hp, fa = S.hp_args(cfg)
    assert fa == dict(dim=32, lr=0.01, reg=0.001, n_neg=2, max_epochs=14)
    assert S.hp_args()[1]["max_epochs"] == 48  # default path unchanged
    assert S.label(3) == "BPR-MF_seed3" and S.label(3, "retuned") == "BPR-MF-retuned_seed3"
    assert S.parse(["x", "--seeds", "0", "1", "--config", "c", "--tag", "t"]) == ([0, 1], "c", "t")
    assert S.parse(["x", "--seeds", "3", "4"]) == ([3, 4], None, None)
    with pytest.raises(SystemExit):
        S.parse(["x", "--seeds", "0", "--tag", "t"])
