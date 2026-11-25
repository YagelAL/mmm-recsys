"""Cheap checks on the BPR 10-seed outputs (skipped if files are missing)."""
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
NEW = ROOT / "results/models/recsys/per_user_seeds10"
OLD = ROOT / "results/models/recsys/per_user"
COLS = {"user", "user_id", "ndcg", "recall", "hitrate"}


def old_name(s):
    return "final_trainval_to_test_final__BPR-MF" + ("" if s == 0 else f"_seed{s}") + ".parquet"


@pytest.mark.parametrize("s", [0, 1, 2])
def test_seeds_reproduce_existing(s):
    new, old = NEW / f"BPR-MF_seed{s}.parquet", OLD / old_name(s)
    if not (new.exists() and old.exists()):
        pytest.skip("files missing")
    assert pd.read_parquet(new).drop(columns="user_id").equals(pd.read_parquet(old).drop(columns="user_id"))  # old copy is git-ignored and holds raw ids


def test_schema_and_summary():
    f = ROOT / "results/recsys_seeds10_bpr.json"
    if not f.exists():
        pytest.skip("summary missing")
    d = json.loads(f.read_text())
    assert d["n_seeds"] == 10 and set(d["per_seed_means"]) == {str(i) for i in range(10)}
    for s in range(10):
        df = pd.read_parquet(NEW / f"BPR-MF_seed{s}.parquet")
        assert COLS <= set(df.columns) and len(df) == d["n_users"]
    for m in ("ndcg", "recall", "hitrate"):
        assert {"mean", "sd_ddof1", "min", "max"} <= set(d["all_seeds_0_9"][m])
