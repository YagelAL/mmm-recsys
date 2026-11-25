"""BPR-MF (user/item embeddings + item bias) in PyTorch, CPU only for determinism.

Determinism: torch/numpy seeds set, torch.use_deterministic_algorithms(True), fixed thread count.
Negatives: uniform over catalog, rejected if in the user's fitting set (resampled up to 5 times).
"""
import time

import numpy as np
import torch

from .evaluate import K, per_user_metrics, recommend

torch.set_num_threads(8)
BATCH = 4096
EVAL_EVERY = 2
PATIENCE = 3  # evaluations without improvement


class BPR(torch.nn.Module):
    def __init__(self, n_users, n_items, dim, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.U = torch.nn.Parameter(torch.randn(n_users, dim, generator=g) * 0.1)
        self.I = torch.nn.Parameter(torch.randn(n_items, dim, generator=g) * 0.1)
        self.b = torch.nn.Parameter(torch.zeros(n_items))

    def scores(self, users):
        return self.U[torch.as_tensor(users)] @ self.I.T + self.b


def _sample_negs(rng, users, n_items, fit_keys):
    neg = rng.integers(0, n_items, users.shape)
    for _ in range(5):
        k = users * n_items + neg
        pos = np.searchsorted(fit_keys, k).clip(max=len(fit_keys) - 1)
        bad = fit_keys[pos] == k
        if not bad.any():
            break
        neg[bad] = rng.integers(0, n_items, int(bad.sum()))
    return neg


def fit_bpr(proto, dim, lr, reg, n_neg, max_epochs, seed, val_proto=None, time_cap=None):
    """Train BPR on proto.fit. If val_proto is given, early-stop on its NDCG@10 and return the best
    epoch's weights; otherwise train exactly max_epochs. Returns (model, info)."""
    torch.manual_seed(seed); torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(seed)
    model = BPR(proto.n_users, proto.n_items, dim, seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    pu = proto.fit["user"].to_numpy(); pi = proto.fit["item"].to_numpy()
    t0 = time.time(); best, best_ep, best_state, bad, hist = -1.0, 0, None, 0, []
    for ep in range(1, max_epochs + 1):
        perm = rng.permutation(len(pu))
        for s in range(0, len(pu), BATCH):
            idx = perm[s:s + BATCH]
            u = np.repeat(pu[idx], n_neg); i = np.repeat(pi[idx], n_neg)
            j = _sample_negs(rng, u, proto.n_items, proto.fit_keys)
            u_t, i_t, j_t = torch.from_numpy(u), torch.from_numpy(i), torch.from_numpy(j)
            eu, ei, ej = model.U[u_t], model.I[i_t], model.I[j_t]
            x = (eu * (ei - ej)).sum(1) + model.b[i_t] - model.b[j_t]
            loss = -torch.nn.functional.logsigmoid(x).mean()
            loss = loss + reg * (eu.pow(2).sum(1) + ei.pow(2).sum(1) + ej.pow(2).sum(1)
                                 + model.b[i_t].pow(2) + model.b[j_t].pow(2)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        if val_proto is not None and ep % EVAL_EVERY == 0:
            with torch.no_grad():
                tk = recommend(model.scores, val_proto.eval_users, val_proto)
                nd = float(per_user_metrics(tk, val_proto.eval_users, val_proto.target_keys,
                                            val_proto.n_items)["ndcg"].mean())
            hist.append((ep, nd))
            if nd > best:
                best, best_ep, bad = nd, ep, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
            if time_cap and time.time() - t0 > time_cap:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"best_epoch": best_ep if val_proto is not None else max_epochs,
                   "val_ndcg": best, "fit_seconds": time.time() - t0, "history": hist}
