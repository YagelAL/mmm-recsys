"""SASRec: sequence building, causality, loss masking, scoring shape, determinism (tiny CPU protocol)."""
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.recsys import sasrec as sr  # noqa: E402
from src.recsys.evaluate import recommend  # noqa: E402

CUT = 1000
N_USERS, N_ITEMS = 12, 15
HP = dict(hidden=16, layers=2, heads=2, dropout=0.1, lr=0.01, weight_decay=1e-4, max_len=6)


def tiny_proto():
    rng = np.random.default_rng(3)
    rows = []
    for u in range(N_USERS):
        for t, i in enumerate(rng.choice(N_ITEMS, 5 + u % 4, replace=False)):
            rows.append((u, int(i), 10 + 5 * t))
    rows += [(0, 14, CUT + 5), (1, 13, CUT)]                  # at/after the cut: must never be used
    fit = pd.DataFrame(rows, columns=["user", "item", "timestamp"])
    fit = fit.sort_values("user", kind="stable").reset_index(drop=True)
    cnt = np.bincount(fit["user"], minlength=N_USERS)
    return SimpleNamespace(
        name="tiny", fit=fit, n_users=N_USERS, n_items=N_ITEMS, cut_ms=CUT,
        fit_items=fit["item"].to_numpy(), fit_indptr=np.concatenate([[0], np.cumsum(cnt)]),
        eval_users=np.arange(N_USERS))


def test_sequences_respect_cut_and_exclude_targets():
    p = tiny_proto()
    seq = sr.build_sequences(p, 8)
    assert seq.shape == (N_USERS, 8)
    for u in range(N_USERS):
        ids = set(seq[u][seq[u] != 0].tolist())
        allowed = set((p.fit[(p.fit.user == u) & (p.fit.timestamp < CUT)]["item"] + 1).tolist())
        assert ids == allowed                                  # nothing at/after the cut, nothing missing


def test_left_pad_last_items_and_tie_order():
    fit = pd.DataFrame({"user": [0, 0, 0, 0], "item": [7, 3, 5, 1], "timestamp": [10, 10, 10, 5]})
    p = SimpleNamespace(fit=fit, n_users=1, cut_ms=100)
    assert sr.build_sequences(p, 6)[0].tolist() == [0, 0, 2, 4, 6, 8]      # ts5:1, then ts10 ties by item 3,5,7
    assert sr.build_sequences(p, 2)[0].tolist() == [6, 8]                   # last 2
    p.fit = fit.iloc[::-1].reset_index(drop=True)                           # input row order must not matter
    assert sr.build_sequences(p, 6)[0].tolist() == [0, 0, 2, 4, 6, 8]


def test_causal_prefix_invariance():
    torch.manual_seed(0)
    m = sr.SASRec(N_ITEMS, 16, 2, 2, 0.3, 6).eval()
    a = torch.tensor([[0, 0, 3, 5, 7, 2]])
    b = a.clone(); b[0, 5] = 9                                # change only the last item
    with torch.no_grad():
        ha, hb = m.encode(a), m.encode(b)
    assert torch.allclose(ha[:, :5], hb[:, :5], atol=1e-6)
    assert not torch.allclose(ha[:, 5], hb[:, 5], atol=1e-6)


def test_pad_targets_ignored_in_loss():
    torch.manual_seed(0)
    m = sr.SASRec(N_ITEMS, 16, 1, 1, 0.0, 6).eval()
    inp = torch.tensor([[0, 0, 3, 5, 7, 2]]); tgt = torch.tensor([[0, 0, 5, 7, 2, 9]])
    base = sr.seq_loss(m, inp, tgt)
    pad_rows = torch.zeros(3, 6, dtype=torch.long)
    assert torch.allclose(base, sr.seq_loss(m, torch.cat([inp, pad_rows]), torch.cat([tgt, pad_rows])))
    tgt2 = tgt.clone(); tgt2[0, :2] = 0
    assert torch.equal(sr.seq_loss(m, inp, tgt2), base)


def test_score_fn_shape_pad_dropped_and_recommend_excludes_fit_items():
    p = tiny_proto()
    m = sr.SASRec(N_ITEMS, 16, 1, 1, 0.1, 6)
    fn = sr.make_score_fn(m, p, torch.device("cpu"))
    sc = fn(np.array([0, 3, 5]))
    assert sc.shape == (3, N_ITEMS) and sc.dtype == torch.float32 and sc.device.type == "cpu"
    assert not m.training                             # score_fn switched to eval()
    tk = recommend(fn, p.eval_users, p, k=5)
    for u in p.eval_users:
        seen = set(p.fit_items[p.fit_indptr[u]:p.fit_indptr[u + 1]].tolist())
        assert not (set(tk[u].tolist()) & seen) and tk[u].max() < N_ITEMS     # real item ids only, no pad slot


def test_cpu_determinism_same_seed_identical_weights():
    p = tiny_proto()
    dev = torch.device("cpu")
    m1, _ = sr.fit(p, HP, 5, dev, max_epochs=2)
    m2, _ = sr.fit(p, HP, 5, dev, max_epochs=2)
    m3, _ = sr.fit(p, HP, 6, dev, max_epochs=2)
    s1, s2, s3 = m1.state_dict(), m2.state_dict(), m3.state_dict()
    assert all(torch.equal(s1[k], s2[k]) for k in s1)
    assert not all(torch.equal(s1[k], s3[k]) for k in s1)


def test_tuning_code_only_touches_tune_protocol():
    src = (Path(__file__).resolve().parents[1] / "src/recsys/sasrec_tune.py").read_text()
    assert "test_final" not in src and not re.search(r'Protocol\("(final|secondary)"\)', src)


def _short_user_proto():
    """users: 0 has 1 item, 1 has 2 items, 2 has 4 items, 3 has none (all-pad row)."""
    rows = [(0, 3, 10), (1, 4, 10), (1, 5, 20)] + [(2, i, 10 + i) for i in range(4)]
    fit = pd.DataFrame(rows, columns=["user", "item", "timestamp"])
    return SimpleNamespace(name="short", fit=fit, n_users=4, n_items=N_ITEMS, cut_ms=CUT, eval_users=np.arange(4))


def test_training_targets_per_user_need_real_input():
    seq = sr.build_sequences(_short_user_proto(), 7)
    m = sr.target_mask(seq[:, :-1], seq[:, 1:])
    assert m.sum(1).tolist() == [0, 1, 3, 0]                    # n real items -> n-1 targets
    assert (seq[:, :-1][m] != 0).all()


def test_short_users_train_without_nan_and_score_all_pad():
    p = _short_user_proto()
    dev = torch.device("cpu")
    model, _ = sr.fit(p, HP, 0, dev, max_epochs=2)               # users with <2 items are dropped from training
    assert all(torch.isfinite(v).all() for v in model.state_dict().values())
    sc = sr.make_score_fn(model, p, dev)(np.arange(4))           # includes length-1 user 0 and all-pad user 3
    assert sc.shape == (4, N_ITEMS) and torch.isfinite(sc).all()
    # a batch whose only real user has 2 items still gives a finite loss
    seq = sr.build_sequences(p, 7)[[1]]
    assert torch.isfinite(sr.seq_loss(model, seq[:, :-1], seq[:, 1:]))


def test_cached_val_sequences_do_not_change_scores():
    p = tiny_proto()
    m = sr.SASRec(N_ITEMS, 16, 1, 1, 0.1, 6)
    a = sr.make_score_fn(m, p, torch.device("cpu"))(np.arange(N_USERS))
    b = sr.make_score_fn(m, p, torch.device("cpu"), seqs=sr.build_sequences(p, 6))(np.arange(N_USERS))
    assert torch.equal(a, b)


@pytest.mark.skipif(not (Path(__file__).resolve().parents[1] / "data/processed/recsys/trainval.parquet").exists(),
                    reason="processed data not present")
@pytest.mark.parametrize("name", ["final", "secondary"])
def test_real_protocols_cut_no_target_in_sequences(name):
    from src.recsys.data import Protocol
    p = Protocol(name)
    seq = sr.build_sequences(p, 50)
    assert p.fit["timestamp"].max() < p.cut_ms and p.target["timestamp"].min() >= p.cut_ms
    assert int(seq.max()) <= p.n_items and set(p.eval_users.tolist()) <= set(p.fit["user"].unique().tolist())
    sub = p.fit[p.fit["user"].isin(p.eval_users[:200])]
    for u, g in sub.groupby("user"):
        want = set((g.sort_values(["timestamp", "item"])["item"].to_numpy()[-50:] + 1).tolist())
        assert set(seq[u][seq[u] != 0].tolist()) == want
