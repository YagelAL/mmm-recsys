"""Leakage and id checks for the Phase 5 recsys split."""
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/processed/recsys"
pytestmark = pytest.mark.skipif(not (D / "train.parquet").exists(), reason="run src/recsys/prepare.py first")


@pytest.fixture(scope="module")
def data():
    s = json.loads((ROOT / "results/recsys_data_stats.json").read_text())
    return (pd.read_parquet(D / "train.parquet"), pd.read_parquet(D / "val.parquet"),
            pd.read_parquet(D / "test.parquet"), s)


def test_time_cuts(data):
    tr, va, te, s = data
    assert tr.timestamp.max() < s["val_cut_ms"]
    assert va.timestamp.min() >= s["val_cut_ms"] and va.timestamp.max() < s["test_cut_ms"]
    assert te.timestamp.min() >= s["test_cut_ms"]


def test_no_unseen_targets(data):
    tr, va, te, _ = data
    for t in (va, te):
        assert t.item.isin(set(tr.item)).all()
        assert t.user.isin(set(tr.user)).all()


def test_ids_contiguous(data):
    tr, *_ = data
    for col in ("user", "item"):
        assert sorted(tr[col].unique()) == list(range(tr[col].nunique()))


def test_no_overlap_pairs(data):
    tr, va, te, _ = data
    key = lambda d: set(zip(d.user, d.item))
    assert not key(tr) & key(va) and not key(tr) & key(te) and not key(va) & key(te)


def test_no_duplicate_pairs_within_split(data):
    for d in data[:3]:
        assert not d.duplicated(["user", "item"]).any()


def test_json_counts_match_parquet(data):
    tr, va, te, s = data
    assert s["train"]["interactions"] == len(tr)
    assert s["val"]["interactions"] == len(va) and s["test"]["interactions"] == len(te)
    tv = pd.read_parquet(D / "trainval.parquet"); tf = pd.read_parquet(D / "test_final.parquet")
    p = s["trainval_protocol"]
    assert p["trainval"]["interactions"] == len(tv) and p["test_final"]["interactions"] == len(tf)


def test_trainval_protocol(data):
    s = data[3]
    tv = pd.read_parquet(D / "trainval.parquet"); tf = pd.read_parquet(D / "test_final.parquet")
    assert tv.timestamp.max() < s["test_cut_ms"] and tf.timestamp.min() >= s["test_cut_ms"]
    assert tf.item.isin(set(tv.item)).all() and tf.user.isin(set(tv.user)).all()
    assert not tv.duplicated(["user", "item"]).any() and not tf.duplicated(["user", "item"]).any()
    assert not set(zip(tv.user, tv.item)) & set(zip(tf.user, tf.item))


def test_kcore_threshold_holds_on_train_and_trainval():
    """Every user and item in the fitting sets has at least K_CORE interactions (P9a)."""
    import sys
    sys.path.insert(0, str(ROOT))
    from src.recsys.prepare import K_CORE
    for f in ("train.parquet", "trainval.parquet"):
        d = pd.read_parquet(D / f)
        assert d.groupby("user").size().min() >= K_CORE, f
        assert d.groupby("item").size().min() >= K_CORE, f
