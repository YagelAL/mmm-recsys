"""Full-ranking top-K evaluation: Recall, NDCG, HitRate, catalog coverage + percentile bootstrap CI."""
import numpy as np
import torch

K = 10
N_BOOT = 1000
BOOT_SEED = 12345


def recommend(score_fn, users, proto, k=K, batch=2048):
    """Top-k item ids per user over ALL catalog items, excluding items in the fitting set.

    score_fn(user_array) -> float tensor [len(users), n_items].
    """
    out = []
    for s in range(0, len(users), batch):
        u = users[s:s + batch]
        sc = score_fn(u).clone()
        rows, cols = [], []
        for r, uu in enumerate(u):
            seen = proto.fit_items[proto.fit_indptr[uu]:proto.fit_indptr[uu + 1]]
            rows.append(np.full(len(seen), r)); cols.append(seen)
        sc[torch.from_numpy(np.concatenate(rows)), torch.from_numpy(np.concatenate(cols))] = -float("inf")
        out.append(torch.topk(sc, k, dim=1).indices.numpy())
    return np.concatenate(out)


def per_user_metrics(topk, users, target_keys, n_items, k=K):
    """Per-user Recall@k, NDCG@k, HitRate@k (binary relevance). topk: [n_users, k] item ids.

    IDCG uses min(|targets|, k) relevant items at the top ranks.
    """
    n = len(users)
    keys = users[:, None] * n_items + topk
    hit = np.isin(keys, target_keys)                                   # [n, k]
    n_tgt = np.diff(np.searchsorted(target_keys, np.stack([users * n_items, (users + 1) * n_items])), axis=0)[0]
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (hit * disc).sum(1)
    idcg = np.cumsum(disc)[np.minimum(n_tgt, k) - 1]
    return {"recall": hit.sum(1) / n_tgt, "ndcg": dcg / idcg, "hitrate": hit.any(1).astype(float)}


def coverage(topk, n_items):
    """Distinct recommended items / catalog size."""
    return len(np.unique(topk)) / n_items


def bootstrap_ci(values, n_boot=N_BOOT, seed=BOOT_SEED, stat=None):
    """95% percentile bootstrap CI over users (resample users with replacement).

    values: [n] (mean) or, with stat=callable(idx)->float, resample indices into stat.
    """
    rng = np.random.default_rng(seed)
    n = len(values)
    est = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        est[b] = values[idx].mean() if stat is None else stat(idx)
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def summarize(topk, users, target_keys, n_items, k=K):
    """Mean + 95% percentile bootstrap CI for each metric, plus n users."""
    pu = per_user_metrics(topk, users, target_keys, n_items, k)
    res = {"n_users": int(len(users))}
    for name, v in pu.items():
        lo, hi = bootstrap_ci(v)
        res[f"{name}@{k}"] = {"mean": float(v.mean()), "ci95": [lo, hi]}
    # coverage is a catalog-level count, not a per-user mean: no CI (a with-replacement resample drops users)
    res[f"coverage@{k}"] = {"point": coverage(topk, n_items)}
    return res


def paired_bootstrap(a, b, n_boot=2000, seed=BOOT_SEED):
    """Paired percentile bootstrap of the mean per-user difference a - b (same users, same order).

    Returns mean diff, 95% CI, n, and wins/losses/ties of a vs b.
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    rng = np.random.default_rng(seed)
    est = np.array([d[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    return {"n": int(n), "mean_diff": float(d.mean()),
            "ci95": [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))],
            "n_boot": n_boot, "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "ties": int((d == 0).sum())}
