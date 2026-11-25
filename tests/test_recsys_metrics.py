"""Hand-computed checks for src/recsys/evaluate.py."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.recsys import evaluate as ev  # noqa: E402

N_ITEMS = 20


def keys(pairs):
    return np.sort(np.array([u * N_ITEMS + i for u, i in pairs]))


def test_metrics_hand_computed():
    # user 0: targets {5,7}; top-3 = [5, 1, 7] -> hits at ranks 1 and 3
    # user 1: targets {2};    top-3 = [9, 8, 6] -> no hit
    users = np.array([0, 1])
    topk = np.array([[5, 1, 7], [9, 8, 6]])
    tk = keys([(0, 5), (0, 7), (1, 2)])
    m = ev.per_user_metrics(topk, users, tk, N_ITEMS, k=3)
    assert np.allclose(m["recall"], [1.0, 0.0])
    assert np.allclose(m["hitrate"], [1.0, 0.0])
    dcg = 1 / np.log2(2) + 1 / np.log2(4)
    idcg = 1 / np.log2(2) + 1 / np.log2(3)
    assert np.allclose(m["ndcg"], [dcg / idcg, 0.0])


def test_idcg_capped_at_k():
    # 5 targets but k=2: perfect top-2 -> NDCG 1, recall 2/5
    users = np.array([0])
    m = ev.per_user_metrics(np.array([[1, 2]]), users, keys([(0, i) for i in range(1, 6)]), N_ITEMS, k=2)
    assert np.isclose(m["ndcg"][0], 1.0) and np.isclose(m["recall"][0], 0.4)


def test_coverage():
    assert ev.coverage(np.array([[1, 2], [2, 3]]), 10) == 0.3


def test_recommend_excludes_seen_and_ranks_all_items():
    import torch

    class P:  # user 0 has items 3,4 in the fitting set
        fit_items = np.array([3, 4]); fit_indptr = np.array([0, 2])
    scores = torch.arange(N_ITEMS, dtype=torch.float32)[None, :]  # best item = 19, then 18...
    tk = ev.recommend(lambda u: scores.expand(len(u), -1), np.array([0]), P, k=3)
    assert list(tk[0]) == [19, 18, 17]
    scores = torch.tensor([[0, 0, 0, 9, 8, 7] + [0] * 14], dtype=torch.float32)
    tk = ev.recommend(lambda u: scores, np.array([0]), P, k=2)
    assert tk[0][0] == 5 and tk[0][1] not in (3, 4, 5)  # best unseen is item 5 (score 7); 2nd is a zero-score tie
    assert 3 not in tk[0] and 4 not in tk[0]


def test_bootstrap_ci_percentile_deterministic():
    v = np.array([0.0, 1.0] * 50)
    lo, hi = ev.bootstrap_ci(v)
    assert (lo, hi) == ev.bootstrap_ci(v)  # fixed seed
    assert 0.35 < lo < 0.5 < hi < 0.65
    assert ev.bootstrap_ci(np.ones(10)) == (1.0, 1.0)


def test_paired_bootstrap():
    a = np.array([1.0, 0.0, 1.0, 1.0] * 25); b = np.array([0.0, 0.0, 1.0, 0.0] * 25)
    r = ev.paired_bootstrap(a, b, n_boot=500)
    assert r["n"] == 100 and np.isclose(r["mean_diff"], 0.5)
    assert (r["wins"], r["losses"], r["ties"]) == (50, 0, 50)
    assert r["ci95"][0] > 0 and r["ci95"][1] <= 1.0 and r == ev.paired_bootstrap(a, b, n_boot=500)
    z = ev.paired_bootstrap(a, a, n_boot=100)
    assert z["mean_diff"] == 0 and z["ci95"] == [0.0, 0.0]


def test_summarize_coverage_is_point_only():
    users = np.array([0, 1])
    topk = np.array([[5, 1, 7], [9, 8, 6]])
    res = ev.summarize(topk, users, keys([(0, 5), (1, 2)]), N_ITEMS, k=3)
    assert res["coverage@3"] == {"point": 6 / N_ITEMS}
    assert "ci95" in res["ndcg@3"] and "ci95" not in res["coverage@3"]


def test_negative_sampler_rejects_seen_items():
    from src.recsys.bpr import _sample_negs
    n_items = 10
    fit_keys = np.sort(np.array([i for i in range(5)]))  # user 0 has seen items 0..4
    users = np.zeros(20000, dtype=np.int64)
    neg = _sample_negs(np.random.default_rng(0), users, n_items, fit_keys)
    # uniform sampling would give 50% seen; with 5 retries the residual is ~0.5**6 = 1.6%
    assert np.isin(neg, np.arange(5)).mean() < 0.03
    assert ((neg >= 0) & (neg < n_items)).all()


def test_recently_popular_uses_only_pre_cut_rows():
    import pandas as pd
    from src.recsys.baselines import DAY_MS, RecentlyPopular

    class P:
        n_items = 4; cut_ms = 100 * DAY_MS
        fit = pd.DataFrame({"user": [0, 1, 2, 3, 4], "item": [0, 1, 1, 2, 2],
                            "timestamp": [1 * DAY_MS, 95 * DAY_MS, 96 * DAY_MS, 50 * DAY_MS, 51 * DAY_MS]})
    s = RecentlyPopular(P(), 10)(np.array([0])).numpy()[0]
    # window = [90d, 100d): item 1 has 2 recent rows, items 0 and 2 none (their old rows only give the <1 tie-break)
    assert s[1] >= 2.0 and s[0] < 1.0 and s[2] < 1.0 and s[3] == 0.0
    assert s[2] > s[0]  # tie-break by global count
