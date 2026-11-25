"""Two tiny BPR trainings with the same seed give identical embeddings; a different seed does not."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.recsys.bpr import fit_bpr  # noqa: E402


def tiny_proto(n_users=30, n_items=40, per_user=6):
    rng = np.random.default_rng(1)
    rows = [(u, i) for u in range(n_users) for i in rng.choice(n_items, per_user, replace=False)]
    fit = pd.DataFrame(rows, columns=["user", "item"])
    keys = np.sort(fit["user"].to_numpy() * n_items + fit["item"].to_numpy())
    return SimpleNamespace(fit=fit, n_users=n_users, n_items=n_items, fit_keys=keys)


def train(seed):
    model, _ = fit_bpr(tiny_proto(), dim=8, lr=0.01, reg=0.01, n_neg=2, max_epochs=3, seed=seed)
    return model.U.detach().clone(), model.I.detach().clone(), model.b.detach().clone()


def test_same_seed_identical_embeddings():
    a, b = train(7), train(7)
    for x, y in zip(a, b):
        assert torch.equal(x, y)


def test_different_seed_differs():
    assert not torch.equal(train(7)[0], train(8)[0])
