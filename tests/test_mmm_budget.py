"""Phase 4 tests: ROAS definition, optimiser constraints, per-draw lift (tiny fake posterior)."""
from pathlib import Path

import numpy as np
import pytest

from src.mmm import budget as B

ROOT = Path(__file__).resolve().parents[1]


def fake(alpha=1e-9):
    """3 draws, 2 channels. alpha ~ 0 makes adstock the identity (weights ~ [1, 0, ...])."""
    return {"alpha": np.full((3, 2), alpha), "lam": np.array([[1.0, 2.0], [1.5, 2.5], [0.5, 3.0]]),
            "beta": np.array([[0.2, 0.1], [0.3, 0.2], [0.1, 0.05]]), "T": 1000.0, "scale": np.array([10.0, 20.0])}


def test_average_roas_definition_per_draw():
    p = fake()
    spend = np.array([[10.0, 5.0], [0.0, 20.0], [5.0, 10.0]])
    cc = B.series_contribution(spend, p, l_max=4)
    x = spend / p["scale"]
    expect = p["beta"][:, None, :] * np.tanh(p["lam"][:, None, :] * x[None] / 2) * 1000.0
    np.testing.assert_allclose(cc, expect, rtol=1e-6, atol=1e-5)
    roas = B.average_roas(cc.sum(axis=1), spend.sum(axis=0))
    np.testing.assert_allclose(roas, expect.sum(axis=1) / spend.sum(axis=0)[None, :], rtol=1e-6, atol=1e-6)
    assert roas.shape == (3, 2)


def test_steady_state_equals_constant_spend_series():
    p = fake(alpha=0.4)
    s = np.array([7.0, 11.0])
    series = B.series_contribution(np.tile(s, (30, 1)), p, l_max=8)[:, -1, :]
    np.testing.assert_allclose(B.steady_state(s, p), series, rtol=1e-9)


def test_marginal_roas_analytic_matches_finite_difference():
    p = fake()
    s = np.array([8.0, 15.0])
    np.testing.assert_allclose(B.marginal_roas(s, p), B.marginal_roas_fd(s, p, rel=1e-6), rtol=1e-4)
    # saturating curve: marginal below average at the same spend
    assert np.all(B.marginal_roas(s, p) < B.steady_state(s, p) / s)


def test_bounds_rule_clips_into_observed_range_and_checks_feasibility():
    avg = np.array([10.0, 10.0])
    lo, hi = B.bounds_rule(avg, np.array([0.0, 6.0]), np.array([12.0, 100.0]))
    np.testing.assert_allclose(lo, [5.0, 6.0]); np.testing.assert_allclose(hi, [12.0, 15.0])
    with pytest.raises(ValueError):
        B.bounds_rule(np.array([10.0, 10.0]), np.zeros(2), np.array([6.0, 6.0]))


def test_true_optimum_respects_total_and_bounds():
    beta, lam, scl = np.array([3.0, 1.0, 2.0]), np.array([2.0, 2.0, 1.0]), np.array([10.0, 10.0, 10.0])
    avg = np.array([10.0, 10.0, 10.0]); lo, hi = 0.5 * avg, 1.5 * avg
    best = B.true_optimum(beta, lam, scl, avg.sum(), lo, hi, avg)
    assert abs(best.sum() - avg.sum()) < 1e-6
    assert np.all(best >= lo - 1e-9) and np.all(best <= hi + 1e-9)
    assert B.true_response(best, beta, lam, scl) >= B.true_response(avg, beta, lam, scl)


def test_lift_is_computed_per_draw():
    p = fake()
    cur, opt = np.array([10.0, 10.0]), np.array([15.0, 5.0])
    e = B.evaluate_allocations(cur, opt, p)
    for s in range(3):
        c = sum(p["beta"][s, i] * np.tanh(p["lam"][s, i] * cur[i] / p["scale"][i] / 2) * 1000 for i in range(2))
        o = sum(p["beta"][s, i] * np.tanh(p["lam"][s, i] * opt[i] / p["scale"][i] / 2) * 1000 for i in range(2))
        assert e["lift"][s] == pytest.approx(o - c)
        assert e["lift_pct"][s] == pytest.approx((o - c) / c)
    assert len(set(np.round(e["lift"], 6))) == 3          # differs across draws, not a single number
    rep = B.lift_report(e, ["a", "b"])
    assert rep["lift_weekly_revenue"]["p_lift_positive"] == pytest.approx(np.mean(e["lift"] > 0))


@pytest.mark.skipif(not (ROOT / "results" / "models" / "mmm_synthetic.nc").exists(), reason="saved model missing")
def test_library_optimizer_respects_total_and_bounds_on_synthetic():
    from src.mmm import optimize as O
    m, p, sp, ch = O.load(O.SYN_NC)
    avg = sp.mean(axis=0)
    lo, hi = B.bounds_rule(avg, sp.min(axis=0), sp.max(axis=0))
    r = B.library_optimize(m, avg.sum(), lo, hi)
    assert r["success"]
    assert abs(r["budgets"].sum() - avg.sum()) < 1e-6 * avg.sum()
    assert np.all(r["budgets"] >= lo - 1e-6) and np.all(r["budgets"] <= hi + 1e-6)
    w = B.window_objective(r["budgets"], sp, p, 8).mean()
    assert w == pytest.approx(r["objective_window_mean_revenue"], rel=1e-9)


def test_steady_state_average_roas_bounds_marginal_on_concave_curve():
    p = fake(alpha=0.4)
    s = np.array([8.0, 15.0])
    avg_roas = B.steady_state_average_roas(s, p)
    np.testing.assert_allclose(avg_roas, B.steady_state(s, p) / s[None, :])
    assert np.all(B.marginal_roas(s, p) <= avg_roas + 1e-12)


def test_bounds_variants_respect_total_and_bounds():
    avg = np.array([10.0, 20.0, 30.0]); sp = np.stack([np.zeros(3), 3 * avg], axis=0)
    beta, lam, scl = np.array([3.0, 1.0, 2.0]), np.array([2.0, 2.0, 1.0]), 3 * avg
    for lo_m, hi_m in [(0.5, 1.1), (0.5, 2.0), (0.0, 2.0), (0.0, 3.0)]:
        lo, hi = B.bounds_rule(avg, sp.min(axis=0), sp.max(axis=0), lo_m, hi_m)
        best = B.true_optimum(beta, lam, scl, avg.sum(), lo, hi, avg)
        assert abs(best.sum() - avg.sum()) < 1e-6
        assert np.all(best >= lo - 1e-9) and np.all(best <= hi + 1e-9)


@pytest.mark.skipif(not (ROOT / "results" / "mmm_budget.json").exists(), reason="results json missing")
def test_saved_bounds_sensitivity_entries_respect_total_and_bounds():
    import json
    d = json.loads((ROOT / "results" / "mmm_budget.json").read_text())["budget_optimization"]
    weekly = d["weekly_total_budget"]
    assert len(d["bounds_sensitivity"]["entries"]) >= 6
    for e in d["bounds_sensitivity"]["entries"].values():
        a, b = e["allocation_weekly"], e["bounds_weekly"]
        assert abs(sum(a.values()) - weekly) < 1e-6 * weekly
        assert all(b[c][0] - 1e-6 <= a[c] <= b[c][1] + 1e-6 for c in a)
