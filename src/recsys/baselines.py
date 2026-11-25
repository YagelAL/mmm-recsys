"""Popularity baselines. score_fn(users) -> [len(users), n_items] tensor (same row for every user)."""
import numpy as np
import torch

DAY_MS = 86_400_000
W_GRID_DAYS = (30, 90, 180, 365)


class MostPopular:
    """Item count over the whole fitting set."""

    def __init__(self, proto):
        self.s = torch.from_numpy(np.bincount(proto.fit["item"], minlength=proto.n_items).astype(np.float32))

    def __call__(self, users):
        return self.s.expand(len(users), -1)


class RecentlyPopular:
    """Item count over the last W days before the fit-period cut; ties (e.g. zero count) broken
    by the global count scaled to stay below 1 interaction."""

    def __init__(self, proto, w_days):
        self.w_days = w_days
        f = proto.fit
        recent = f[f["timestamp"] >= proto.cut_ms - w_days * DAY_MS]
        rc = np.bincount(recent["item"], minlength=proto.n_items).astype(np.float64)
        gc = np.bincount(f["item"], minlength=proto.n_items).astype(np.float64)
        self.s = torch.from_numpy((rc + 0.5 * gc / gc.max()).astype(np.float32))

    def __call__(self, users):
        return self.s.expand(len(users), -1)
