"""Phase 4 numerics: contribution, ROAS, response curves and budget evaluation, per posterior draw.

Everything here works on posterior draws stacked to a sample axis S (chain x draw) and uses the
pymc_marketing 1.3.0 MMM transformation order: geometric adstock (normalised weights, l_max)
THEN logistic saturation, per channel, on spend / channel_scale (max-abs, over the training weeks):

    x_t   = spend_t / channel_scale
    a_t   = sum_{k<l_max} w_k x_{t-k},  w_k = alpha^k / sum_j alpha^j
    contr = beta * (1 - exp(-lam a)) / (1 + exp(-lam a)) * T      (= beta * tanh(lam a / 2) * T)

T = target scale (max training revenue), so contr is in ORIGINAL revenue units.

DEFINITIONS (also saved in results/mmm_budget.json)
  historical average ROAS (actual bursty spend) = sum_t channel_contribution_t (revenue units, the 208
                  observed weeks) / sum_t spend_t (same weeks), per posterior draw. Robyn spend is
                  bursty (zero in many weeks, peaks 3-11x the mean), and peak weeks saturate, so this
                  number is NOT comparable with marginal ROAS below. Carry-over after the last
                  observed week is not counted.
  steady-state average ROAS = steady_state_contribution(avg weekly spend) / avg weekly spend, per draw
                  (same spend every week). Like-for-like partner of marginal ROAS: on a concave curve
                  through the origin marginal <= steady-state average, always.
  marginal ROAS = d(steady-state weekly contribution) / d(weekly spend) at the CURRENT AVERAGE
                  weekly spend, per draw (analytic derivative, finite-difference check +1%).
                  Steady state = the same spend every week for a long time, so adstock equals x.
  response curve = steady-state weekly contribution as a function of constant weekly spend.
"""
from __future__ import annotations

import numpy as np
import xarray as xr

from src.mmm import evaluate as ev

PROB = ev.PROB


def hdi(draws: np.ndarray, prob: float = PROB) -> list[float]:
    lo, hi = ev.hdi_bounds(np.asarray(draws, float), prob)
    return [lo, hi]


def summary(draws: np.ndarray) -> dict:
    return {"mean": float(np.mean(draws)), "hdi94": hdi(draws)}


def posterior_params(post: xr.Dataset | xr.DataTree, T: float, scale: np.ndarray) -> dict:
    """Stack alpha, lam, beta to arrays (S, C). `post` is the posterior group."""
    def get(n):
        return post[n].stack(s=("chain", "draw")).transpose("s", "channel").values.astype(float)
    return {"alpha": get("adstock_alpha"), "lam": get("saturation_lam"), "beta": get("saturation_beta"),
            "T": float(T), "scale": np.asarray(scale, float)}


def geometric_adstock(x: np.ndarray, alpha: np.ndarray, l_max: int) -> np.ndarray:
    """x (n, C) scaled spend, alpha (S, C) -> (S, n, C), normalised weights, zeros before week 0."""
    n = x.shape[0]
    k = np.arange(l_max)
    w = alpha[:, None, :] ** k[None, :, None]                 # (S, L, C)
    w = w / w.sum(axis=1, keepdims=True)
    xpad = np.concatenate([np.zeros((l_max - 1, x.shape[1])), x], axis=0)
    out = np.zeros((alpha.shape[0], n, x.shape[1]))
    for j in range(l_max):
        out += w[:, j, None, :] * xpad[l_max - 1 - j: l_max - 1 - j + n, :][None]
    return out


def saturate(a: np.ndarray, lam: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """beta * (1 - exp(-lam a)) / (1 + exp(-lam a)); lam, beta broadcast against a."""
    return beta * np.tanh(lam * a / 2.0)


def series_contribution(spend: np.ndarray, p: dict, l_max: int) -> np.ndarray:
    """Channel contribution per week in revenue units, (S, n, C), from a spend series (n, C)."""
    a = geometric_adstock(spend / p["scale"], p["alpha"], l_max)
    return saturate(a, p["lam"][:, None, :], p["beta"][:, None, :]) * p["T"]


def steady_state(spend: np.ndarray, p: dict) -> np.ndarray:
    """Weekly contribution at constant weekly spend (..., C) -> (S, ..., C), revenue units."""
    spend = np.asarray(spend, float)
    sh = (p["lam"].shape[0],) + (1,) * (spend.ndim - 1) + (p["lam"].shape[1],)
    x = spend[None] / p["scale"]
    return saturate(x, p["lam"].reshape(sh), p["beta"].reshape(sh)) * p["T"]


def average_roas(total_contribution: np.ndarray, total_spend: np.ndarray) -> np.ndarray:
    """(S, C) total channel contribution / (C,) total spend -> (S, C)."""
    return total_contribution / np.asarray(total_spend, float)[None, :]


def steady_state_average_roas(spend: np.ndarray, p: dict) -> np.ndarray:
    """Steady-state contribution / constant weekly spend (C,) -> (S, C); like-for-like with marginal ROAS."""
    spend = np.asarray(spend, float)
    return steady_state(spend, p) / spend[None, :]


def marginal_roas(spend: np.ndarray, p: dict) -> np.ndarray:
    """Analytic d weekly contribution / d weekly spend at constant spend (C,) -> (S, C).

    d/ds [beta T tanh(lam s / (2 scale))] = beta T lam / (2 scale) * sech^2(lam s / (2 scale)).
    """
    z = p["lam"] * np.asarray(spend, float)[None, :] / p["scale"][None, :] / 2.0
    return p["beta"] * p["T"] * p["lam"] / (2.0 * p["scale"][None, :]) / np.cosh(z) ** 2


def marginal_roas_fd(spend: np.ndarray, p: dict, rel: float = 0.01) -> np.ndarray:
    """Finite-difference marginal ROAS for +rel of spend, per channel separately (S, C)."""
    spend = np.asarray(spend, float)
    base = steady_state(spend, p)
    out = np.zeros_like(base)
    for c in range(len(spend)):
        s2 = spend.copy(); s2[c] *= 1 + rel
        out[:, c] = (steady_state(s2, p)[:, c] - base[:, c]) / (spend[c] * rel)
    return out


def bounds_rule(avg: np.ndarray, obs_min: np.ndarray, obs_max: np.ndarray,
                lo_mult: float = 0.5, hi_mult: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    """[0.5, 1.5] x current average weekly spend, clipped into the observed [min, max] spend range."""
    lo = np.maximum(lo_mult * avg, obs_min)
    hi = np.minimum(hi_mult * avg, obs_max)
    if np.any(lo > hi):
        raise ValueError("empty bounds after clipping to the observed range")
    if lo.sum() > avg.sum() or hi.sum() < avg.sum():
        raise ValueError("total budget infeasible under the bounds")
    return lo, hi


def evaluate_allocations(current: np.ndarray, optimized: np.ndarray, p: dict) -> dict:
    """Per-draw steady-state weekly media contribution of both allocations, lift = optimized - current."""
    cur = steady_state(current, p)                 # (S, C)
    opt = steady_state(optimized, p)
    cur_t, opt_t = cur.sum(axis=1), opt.sum(axis=1)
    lift = opt_t - cur_t
    pct = lift / cur_t
    return {"current_weekly": cur_t, "optimized_weekly": opt_t, "lift": lift, "lift_pct": pct,
            "per_channel_lift": opt - cur}


def p_label(lift: np.ndarray) -> str:
    """'> 0.999 (model-conditional)' when every draw is positive, else the draw fraction (model-conditional)."""
    pr = float(np.mean(lift > 0))
    return "> 0.999 (model-conditional)" if pr == 1.0 else f"{pr:.3f} (model-conditional)"


def lift_report(ev_out: dict, channels: list[str], mean_weekly_revenue: float | None = None) -> dict:
    rev = {} if mean_weekly_revenue is None else {
        "lift_pct_of_mean_weekly_total_revenue": {
            "base": f"mean weekly TOTAL revenue over the 208 observed weeks = {mean_weekly_revenue:.1f}",
            **summary(ev_out["lift"] / mean_weekly_revenue)}}
    return {**rev, "current_split_held_constant_weekly_contribution": summary(ev_out["current_weekly"]),
            "optimized_split_held_constant_weekly_contribution": summary(ev_out["optimized_weekly"]),
            "lift_weekly_revenue": {**summary(ev_out["lift"]), "p_lift_positive": float(np.mean(ev_out["lift"] > 0)), "n_draws_positive": int(np.sum(ev_out["lift"] > 0)), "n_draws": int(len(ev_out["lift"])), "p_lift_positive_reported": p_label(ev_out["lift"])},
            "lift_pct_of_current_media_contribution": {"base": "steady-state weekly media contribution of the current split held constant (per draw)", **summary(ev_out["lift_pct"]),
                                                       "p_lift_positive": float(np.mean(ev_out["lift_pct"] > 0))},
            "lift_by_channel_weekly_revenue": {c: summary(ev_out["per_channel_lift"][:, i]) for i, c in enumerate(channels)}}


def library_optimize(mmm, weekly_budget: float, lo: np.ndarray, hi: np.ndarray, n_weeks: int = 52) -> dict:
    """pymc_marketing 1.3.0 `MMM.budget_optimizer(...).allocate_budget(...)` (SLSQP).

    The window starts the week after the last training week; budgets are PER PERIOD (weekly) money
    and the same allocation is spent every week (default uniform distribution over the window). The
    default utility `average_response` is the MEAN over posterior draws of
    `total_media_contribution_original_scale` (window + 8 carry-over weeks), so the optimiser
    maximises the posterior-mean contribution, not a risk-adjusted one.
    """
    import pandas as pd
    channels = [str(c) for c in mmm.channel_columns]
    dates = pd.DatetimeIndex(mmm.idata.constant_data.coords["date"].values)
    start = dates[-1] + pd.Timedelta(weeks=1)
    end = start + pd.Timedelta(weeks=n_weeks - 1)
    opt = mmm.budget_optimizer(start, end)
    if int(opt.num_periods) != n_weeks:
        raise RuntimeError(f"num_periods {opt.num_periods} != {n_weeks}")
    bounds = xr.DataArray(np.stack([lo, hi], axis=1), dims=("channel", "bound"), coords={"channel": channels})
    res = opt.allocate_budget(total_budget=float(weekly_budget), budget_bounds=bounds)
    sr = res.scipy_result
    return {"budgets": np.asarray(res.budgets.values, float), "window": [str(start.date()), str(end.date())],
            "num_periods": n_weeks, "objective_window_mean_revenue": float(-sr.fun), "success": bool(sr.success),
            "message": str(sr.message), "nit": int(getattr(sr, "nit", -1))}


def window_objective(alloc: np.ndarray, hist_spend: np.ndarray, p: dict, l_max: int, n_weeks: int = 52) -> np.ndarray:
    """Per-draw total contribution (revenue) of the library's optimisation window, my numpy version.

    Dates = l_max observed weeks before the window (carry-in, observed spend) + n_weeks planned weeks
    (constant `alloc`) + l_max carry-over weeks (zero spend). Used to cross-check the library objective.
    """
    spend = np.vstack([hist_spend[-l_max:], np.tile(alloc, (n_weeks, 1)), np.zeros((l_max, len(alloc)))])
    return series_contribution(spend, p, l_max).sum(axis=(1, 2))


def optimum_mean_steady_state(p: dict, weekly_budget: float, lo: np.ndarray, hi: np.ndarray, x0: np.ndarray) -> np.ndarray:
    """scipy SLSQP optimum of the posterior-MEAN steady-state weekly contribution (cross-check)."""
    from scipy.optimize import minimize
    res = minimize(lambda s: -steady_state(s, p).sum(axis=1).mean(), x0, method="SLSQP",
                   bounds=list(zip(lo, hi)), constraints=[{"type": "eq", "fun": lambda s: s.sum() - weekly_budget}],
                   options={"ftol": 1e-12, "maxiter": 500})
    return res.x


def true_optimum(beta_raw: np.ndarray, lam: np.ndarray, scale: np.ndarray, weekly_budget: float,
                 lo: np.ndarray, hi: np.ndarray, x0: np.ndarray, info: dict | None = None) -> np.ndarray:
    """True steady-state optimum from known parameters (beta in revenue units), scipy SLSQP.
    If `info` is given it is filled with first_pass_success / retry_used / success."""
    from scipy.optimize import minimize
    f = lambda s: -float(np.sum(beta_raw * np.tanh(lam * s / scale / 2.0)))
    res = minimize(f, x0, method="SLSQP", bounds=list(zip(lo, hi)),
                   constraints=[{"type": "eq", "fun": lambda s: s.sum() - weekly_budget}],
                   options={"ftol": 1e-14, "maxiter": 500})
    first_ok = bool(res.success)
    if not res.success:      # SLSQP line-search can stall at ftol 1e-14 on corner optima: retry from its point, looser ftol
        res = minimize(f, np.clip(res.x, lo, hi), method="SLSQP", bounds=list(zip(lo, hi)),
                       constraints=[{"type": "eq", "fun": lambda s: s.sum() - weekly_budget}], options={"ftol": 1e-10, "maxiter": 500})
    if info is not None:
        info.update(first_pass_success=first_ok, retry_used=not first_ok, success=bool(res.success))
    if not res.success:
        raise RuntimeError(res.message)
    return res.x


def true_response(alloc: np.ndarray, beta_raw: np.ndarray, lam: np.ndarray, scale: np.ndarray) -> float:
    return float(np.sum(beta_raw * np.tanh(lam * np.asarray(alloc) / scale / 2.0)))
