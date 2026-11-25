import numpy as np
import pytest

from src.recsys import aggregate_seeds10 as A


def test_seed_stats_and_bootstrap_detects_gap():
    rng = np.random.default_rng(0)
    a = rng.normal(0.02, 0.01, (300, 4)) + 0.0
    b = rng.normal(0.00, 0.01, (300, 3))
    s = A.seed_stats(a)
    assert s["min"] <= s["mean"] <= s["max"] and len(s["per_seed_means"]) == 4
    r = A.two_level_diff(a, b, np.random.default_rng(1), B=200)
    assert r["excludes_zero"] and r["ci95"][0] < r["point"] < r["ci95"][1]


def test_real_outputs_consistent():
    f = A.ROOT / "results/recsys_seeds10.json"
    if not f.exists():
        pytest.skip("not built")
    import json
    d = json.loads(f.read_text())
    ref, m = A.load_models()
    assert d["n_users"] == len(ref) == 8933
    assert abs(d["models"]["SASRec"]["ndcg"]["mean"] - m["SASRec"]["ndcg"].mean()) < 1e-12


def _write_models(d, users, perturb=None):
    import pandas as pd
    n = len(users)
    rng = np.random.default_rng(0)
    labels = ([f"SASRec_final_seed{s}" for s in A.SEEDS] + [f"BPR-MF_seed{s}" for s in A.SEEDS]
              + ["MostPopular", A.RP])
    for l in labels:
        df = pd.DataFrame({"user": users, "user_id": users, **{m: rng.random(n) for m in A.METRICS}})
        if perturb == l:
            df = df.iloc[::-1].reset_index(drop=True)
        df.to_parquet(d / f"{l}.parquet")


def test_load_models_user_alignment_assert(tmp_path):
    users = np.arange(20)
    _write_models(tmp_path, users)
    ref, m = A.load_models(tmp_path)
    assert len(ref) == 20 and m["SASRec"]["ndcg"].shape == (20, 10) and m[A.RP]["ndcg"].shape == (20, 1)
    bad = tmp_path / "bad"
    bad.mkdir()
    _write_models(bad, users, perturb="BPR-MF_seed3")
    with pytest.raises(AssertionError, match="user mismatch"):
        A.load_models(bad)


def test_compare_slices_and_n_seeds_other():
    rng = np.random.default_rng(0)
    models = {"SASRec": {"ndcg": rng.random((30, 10))}, "BPR-MF": {"ndcg": rng.random((30, 10))},
              A.RP: {"ndcg": rng.random((30, 1))}}
    full = A.compare(models, slice(0, 10), np.random.default_rng(1))
    sens = A.compare(models, slice(1, 10), np.random.default_rng(1))
    assert full["SASRec_vs_BPR-MF"]["n_seeds_sasrec"] == 10 and full["SASRec_vs_BPR-MF"]["n_seeds_other"] == 10
    assert sens["SASRec_vs_BPR-MF"]["n_seeds_sasrec"] == 9 and sens["SASRec_vs_BPR-MF"]["n_seeds_other"] == 9
    for r in (full, sens):
        assert r[f"SASRec_vs_{A.RP}"]["n_seeds_other"] == 1
    s = models["SASRec"]["ndcg"]
    assert sens[f"SASRec_vs_{A.RP}"]["point"] == pytest.approx(s[:, 1:].mean() - models[A.RP]["ndcg"].mean())
    assert sens["SASRec_vs_BPR-MF"]["point"] == pytest.approx(s[:, 1:].mean() - models["BPR-MF"]["ndcg"][:, 1:].mean())


def test_retuned_model_optional(tmp_path):
    users = np.arange(20)
    _write_models(tmp_path, users)
    _, m = A.load_models(tmp_path)
    assert A.RETUNED not in m
    import pandas as pd
    rng = np.random.default_rng(5)
    for s in A.SEEDS:
        pd.DataFrame({"user": users, "user_id": users, **{k: rng.random(20) for k in A.METRICS}}).to_parquet(
            tmp_path / f"{A.RETUNED}_seed{s}.parquet")
    _, m2 = A.load_models(tmp_path)
    assert m2[A.RETUNED]["ndcg"].shape == (20, 10)
    base = A.compare(m, slice(1, 10), np.random.default_rng(1))
    new = A.compare(m2, slice(1, 10), np.random.default_rng(1))
    assert f"SASRec_vs_{A.RETUNED}" in new and f"SASRec_vs_{A.RETUNED}" not in base
    for k in base:  # existing rows unchanged
        assert base[k] == new[k]
    assert new[f"SASRec_vs_{A.RETUNED}"]["n_seeds_other"] == 9


def test_main_order_existing_rows_unchanged_with_retuned(tmp_path):
    users = np.arange(20)
    _write_models(tmp_path, users)
    _, m = A.load_models(tmp_path)
    import pandas as pd
    rng = np.random.default_rng(5)
    for s in A.SEEDS:
        pd.DataFrame({"user": users, "user_id": users, **{k: rng.random(20) for k in A.METRICS}}).to_parquet(
            tmp_path / f"{A.RETUNED}_seed{s}.parquet")
    _, m2 = A.load_models(tmp_path)
    p0, s0 = A.run_compares(m)
    p1, s1 = A.run_compares(m2)
    for base, new in ((p0, p1), (s0, s1)):
        assert f"SASRec_vs_{A.RETUNED}" in new
        for k in base:
            assert base[k] == new[k]
