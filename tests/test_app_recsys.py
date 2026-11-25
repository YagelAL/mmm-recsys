"""Tests for app/data_loading.py on the real artifacts (fast, read-only)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
import data_loading as dl  # noqa: E402


@pytest.fixture(scope="module")
def metrics():
    return dl.load_json(dl.METRICS_JSON)


@pytest.fixture(scope="module")
def data():
    return dl.load_user_data()


def test_main_table_matches_json(metrics):
    final = metrics["protocols"][dl.FINAL]
    t = dl.model_table(final)
    assert list(t["Model"]) == list(final["models"])
    assert (t["n users"] == 8933).all()
    bpr = t[t["Model"] == "BPR-MF"].iloc[0]
    m = final["models"]["BPR-MF"]["metrics"]["ndcg@10"]
    assert bpr["ndcg@10"].startswith(f"{m['mean']:.4f}")
    assert "(point)" in bpr["coverage@10"]


def test_other_tables(metrics):
    final = metrics["protocols"][dl.FINAL]
    assert list(dl.w_sensitivity_table(final)["W (days)"]) == [30, 90, 180, 365]
    assert len(dl.paired_table(final)) == 2
    assert len(dl.paired_seeds_table(final)) == 4
    assert list(dl.seed_table(final)["Seed"]) == ["0", "1", "2", "mean", "min", "max"]
    assert "2000" in dl.ci_method(metrics)
    val = metrics["protocols"]["validation_train_to_val"]
    assert dl.seed_table(val).empty and dl.paired_seeds_table(val).empty


def test_missing_file_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="Missing artifact"):
        dl.load_json(tmp_path / "nope.json")


def test_user_views(data):
    users = dl.final_users(data)
    assert len(users) == 8933
    user = int(users["user"].iloc[0])
    hist = dl.user_history(data, user)
    assert len(hist) > 0 and hist["date"].is_monotonic_increasing
    bpr = dl.bpr_top10(data, user)
    pop = dl.popular_top10(data, user)
    assert len(bpr) == 10 and len(pop) == 10 and len(set(pop)) == 10
    assert not set(pop) & set(hist["item_id"])  # seen items excluded
    assert not set(bpr) & set(hist["item_id"])


def test_hits_marked(data):
    users = dl.final_users(data)
    found = False
    for user in users["user"].head(2000):
        test_items = dl.user_test_items(data, int(user))
        bpr = dl.bpr_top10(data, int(user))
        t = dl.mark_hits(bpr, test_items)
        assert set(t.loc[t["hit"] == "HIT", "item_id"]) == set(bpr) & test_items
        found |= (t["hit"] == "HIT").any()
    assert found


def test_hit_rate_matches_metrics(metrics, data):
    """Share of users with >=1 BPR hit equals the stored hitrate@10 (seed 0)."""
    users = dl.final_users(data)
    t = data["test_final"]
    ids = data["item_map"].set_index("item")["item_id"]
    tf = t.assign(item_id=t["item"].map(ids)).groupby("user")["item_id"].apply(set)
    top = data["bpr_top10"].groupby("user")["item_id"].apply(set)
    hr = sum(bool(top[u] & tf.get(u, set())) for u in users["user"]) / len(users)
    stored = metrics["protocols"][dl.FINAL]["models"]["BPR-MF"]["metrics"]["hitrate@10"]["mean"]
    assert hr == pytest.approx(stored, abs=1e-9)


def test_find_users(data):
    users = dl.final_users(data)
    uid = users["user_id"].iloc[5]
    assert uid in set(dl.find_users(users, uid[1:3])["user_id"])
    assert len(dl.find_users(users, "")) == len(users)
