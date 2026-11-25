"""Phase 4 runner: ROAS, response curves, budget optimisation on the saved Robyn posterior, plus a
synthetic validation against the true optimum. Loads saved .nc models read-only (no refit).

    .venv/bin/python -m src.mmm.optimize

Writes results/mmm_budget.json and results/plots/phase4_*.png. No random numbers are used
(the optimiser is deterministic SLSQP, summaries use all 4000 draws); `seed` is recorded for the
upstream fits only. See budget.py for the ROAS / marginal ROAS / response curve definitions.
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.mmm import budget as B

ROOT = Path(__file__).resolve().parents[2]
PLOTS = ROOT / "results" / "plots"
REAL_NC = ROOT / "results" / "models" / "mmm_real_full.nc"
SYN_NC = ROOT / "results" / "models" / "mmm_synthetic.nc"
N_WEEKS = 52
L_MAX = 8
LO_MULT, HI_MULT = 0.5, 1.5
SENS_BOUNDS = [(0.5, 1.1), (0.5, 1.25), (0.5, 1.5), (0.5, 2.0), (0.0, 2.0), (0.0, 3.0)]
SYN_WIDER_BOUNDS = [(0.5, 2.0), (0.0, 3.0)]


def load(path):
    from pymc_marketing.mmm.mmm import MMM
    m = MMM.load(str(path))
    cd = m.idata.constant_data
    T = float(cd.target_scale)
    sp = cd.channel_data.values.astype(float)
    p = B.posterior_params(m.idata.posterior, T, cd.channel_scale.values)
    return m, p, sp, [str(c) for c in m.channel_columns]


def real_outputs(m, p, sp, ch):
    T = p["T"]
    cc = B.series_contribution(sp, p, L_MAX)                          # (S, n, C) revenue units
    ref = m.idata.posterior.channel_contribution.stack(s=("chain", "draw")).transpose("s", "date", "channel").values * T
    recon = float(np.abs(cc - ref).max())
    tot = cc.sum(axis=1)                                              # (S, C)
    media = tot.sum(axis=1)
    shares = tot / media[:, None]
    spend_tot = sp.sum(axis=0)
    aroas = B.average_roas(tot, spend_tot)
    avg = sp.mean(axis=0)
    mroas = B.marginal_roas(avg, p)
    mfd = B.marginal_roas_fd(avg, p)
    ssroas = B.steady_state_average_roas(avg, p)
    out = {"reconstruction_max_abs_diff_vs_library_channel_contribution": recon, "channels": ch,
           "spend": {c: {"total_208w": float(spend_tot[i]), "avg_weekly": float(avg[i]), "min_weekly": float(sp[:, i].min()),
                         "max_weekly": float(sp[:, i].max()), "spend_share": float(spend_tot[i] / spend_tot.sum())}
                     for i, c in enumerate(ch)},
           "contribution": {c: {"total_revenue_units": B.summary(tot[:, i]), "share_of_media": B.summary(shares[:, i]),
                                "share_of_total_revenue": B.summary(tot[:, i] / (m.idata.constant_data.target_data.values.sum()))}
                            for i, c in enumerate(ch)},
           "total_media_contribution": B.summary(media),
           "roas_historical_average_actual_bursty_spend": {c: B.summary(aroas[:, i]) for i, c in enumerate(ch)},
           "roas_steady_state_average_at_avg_weekly_spend": {c: B.summary(ssroas[:, i]) for i, c in enumerate(ch)},
           "roas_marginal_at_avg_weekly_spend": {c: {**B.summary(mroas[:, i]),
                                                     "finite_diff_plus1pct_mean": float(mfd[:, i].mean()),
                                                     "analytic_vs_fd_max_rel_diff": float(np.max(np.abs(mroas[:, i].mean() - mfd[:, i].mean()) / mroas[:, i].mean()))}
                                                 for i, c in enumerate(ch)},
           "p_marginal_lt_steady_state_average": {c: float(np.mean(mroas[:, i] < ssroas[:, i])) for i, c in enumerate(ch)},
           "marginal_over_steady_state_average_ratio": {c: B.summary(mroas[:, i] / ssroas[:, i]) for i, c in enumerate(ch)},
           "roas_note": "Compare marginal ROAS ONLY with the steady-state average ROAS (same basis). The historical average ROAS uses the actual bursty "
                        "spend (zero in many weeks, peaks 3-11x the mean; peak weeks saturate) and is lower than the steady-state average for that reason, "
                        "so it is not comparable with marginal ROAS (marginal > historical average is a Jensen/bursty-spend effect, not a curve property)."}
    return out, cc, tot, shares, aroas, mroas, ssroas


def curves(p, sp, ch, n_grid=60, max_mult=2.0):
    grid = np.stack([np.linspace(0, max_mult * sp[:, i].max(), n_grid) for i in range(len(ch))], axis=1)  # (G, C)
    resp = np.stack([B.steady_state(np.tile(grid[:, i:i + 1], (1, len(ch))), p)[:, :, i] for i in range(len(ch))], axis=2)  # (S, G, C)
    return grid, resp


def variant(m, p, sp, ch, lo_mult, hi_mult, rev):
    """Library optimiser (SLSQP, same call as the primary result) under bounds [lo_mult, hi_mult] x avg."""
    avg = sp.mean(axis=0); weekly = float(avg.sum())
    lo, hi = B.bounds_rule(avg, sp.min(axis=0), sp.max(axis=0), lo_mult, hi_mult)
    lib = B.library_optimize(m, weekly, lo, hi, N_WEEKS)
    opt = lib["budgets"]
    e = B.evaluate_allocations(avg, opt, p)
    out = {"lower_mult": lo_mult, "upper_mult": hi_mult, "optimizer": "pymc_marketing library budget_optimizer (SLSQP)",
           "library_success": lib["success"],
           "bounds_weekly": {c: [float(lo[i]), float(hi[i])] for i, c in enumerate(ch)},
           "allocation_weekly": {c: float(opt[i]) for i, c in enumerate(ch)},
           "ratio_to_current": {c: float(opt[i] / avg[i]) for i, c in enumerate(ch)},
           "at_bound": {c: ("upper" if np.isclose(opt[i], hi[i], rtol=1e-6) else "lower" if np.isclose(opt[i], lo[i], rtol=1e-6, atol=1e-6) else "interior")
                        for i, c in enumerate(ch)},
           "sum_constraint_residual": float(opt.sum() - weekly),
           "lift_weekly_revenue": {**B.summary(e["lift"]), "n_draws_positive": int(np.sum(e["lift"] > 0)), "n_draws": int(len(e["lift"])), "p_lift_positive_reported": B.p_label(e["lift"])},
           "lift_pct_of_current_media_contribution": {"base": "steady-state weekly media contribution, current split held constant", **B.summary(e["lift_pct"])},
           "lift_pct_of_mean_weekly_total_revenue": {"base": f"mean weekly total revenue = {rev:.1f}", **B.summary(e["lift"] / rev)}}
    return out, opt, e, avg, lo, hi


def sensitivity_block(m, p, sp, ch, rev):
    return {"definition": "same library optimiser, total weekly budget fixed, per-channel bounds [lower, upper] x current average weekly spend "
                          "(clipped into the observed weekly [min, max]); lift = steady-state weekly media contribution, optimised split held "
                          "constant minus current split held constant, per draw",
            "entries": {f"lo{lo}_hi{hi}": variant(m, p, sp, ch, lo, hi, rev)[0] for lo, hi in SENS_BOUNDS}}


def budget_block(m, p, sp, ch, tag):
    avg = sp.mean(axis=0); weekly = float(avg.sum())
    lo, hi = B.bounds_rule(avg, sp.min(axis=0), sp.max(axis=0), LO_MULT, HI_MULT)
    t0 = time.time()
    lib = B.library_optimize(m, weekly, lo, hi, N_WEEKS)
    rt = time.time() - t0
    opt = lib["budgets"]
    e = B.evaluate_allocations(avg, opt, p)
    wcheck = float(B.window_objective(opt, sp, p, L_MAX, N_WEEKS).mean())
    ss_opt = B.optimum_mean_steady_state(p, weekly, lo, hi, avg)
    e_ss = B.evaluate_allocations(avg, ss_opt, p)
    cur_window = float(B.window_objective(avg, sp, p, L_MAX, N_WEEKS).mean())
    return {
        "weekly_total_budget": weekly, "bounds_rule": f"[{LO_MULT}x, {HI_MULT}x] of current average weekly spend per channel, "
                                                      "clipped into the observed weekly [min, max] spend of that channel",
        "bounds_weekly": {c: [float(lo[i]), float(hi[i])] for i, c in enumerate(ch)},
        "current_allocation_weekly": {c: float(avg[i]) for i, c in enumerate(ch)},
        "optimized_allocation_weekly": {c: float(opt[i]) for i, c in enumerate(ch)},
        "optimized_vs_current_ratio": {c: float(opt[i] / avg[i]) for i, c in enumerate(ch)},
        "optimized_share_of_budget": {c: float(opt[i] / weekly) for i, c in enumerate(ch)},
        "current_share_of_budget": {c: float(avg[i] / weekly) for i, c in enumerate(ch)},
        "sum_constraint_residual": float(opt.sum() - weekly),
        "at_bound": {c: ("upper" if np.isclose(opt[i], hi[i]) else "lower" if np.isclose(opt[i], lo[i]) else "interior") for i, c in enumerate(ch)},
        "evaluation_steady_state_weekly": B.lift_report(e, ch),
        "optimizer": {"library": "pymc_marketing 1.3.0 MMM.budget_optimizer(start, end).allocate_budget (scipy SLSQP, defaults)",
                      "utility": "average_response: posterior MEAN of total_media_contribution_original_scale (window + 8 carry-over weeks)",
                      "budget_units": "per period (weekly); same allocation every week of the window",
                      "window": lib["window"], "num_periods": lib["num_periods"], "success": lib["success"], "message": lib["message"],
                      "nit": lib["nit"], "runtime_seconds": round(rt, 1), "objective_window_mean_revenue": lib["objective_window_mean_revenue"],
                      "numpy_window_objective_recomputed": wcheck,
                      "numpy_vs_library_abs_diff": abs(wcheck - lib["objective_window_mean_revenue"]),
                      "current_window_objective_mean": cur_window,
                      "window_lift_mean_revenue_52w": lib["objective_window_mean_revenue"] - cur_window,
                      "note_window_vs_steady_state": "the library optimises the 52-week window objective (cold carry-in from the last 8 observed weeks, 8 carry-over weeks); "
                                                     "headline lift is evaluated on the steady-state weekly contribution (same definition as the response curves)."},
        "crosscheck_scipy_posterior_mean_steady_state_optimum": {
            "allocation_weekly": {c: float(ss_opt[i]) for i, c in enumerate(ch)},
            "max_abs_diff_vs_library_weekly": float(np.abs(ss_opt - opt).max()),
            "mean_steady_state_lift_of_library_alloc": float(e["lift"].mean()), "mean_steady_state_lift_of_scipy_alloc": float(e_ss["lift"].mean())},
    }, e, avg, opt, lo, hi


def synthetic_wider(m, p, sp, ch, beta, lam, scl, rev):
    out = {}
    for lo_m, hi_m in SYN_WIDER_BOUNDS:
        v, opt, e, avg, lo, hi = variant(m, p, sp, ch, lo_m, hi_m, rev)
        to_info = {}
        best = B.true_optimum(beta, lam, scl, avg.sum(), lo, hi, avg, to_info)
        v["true_optimum_solver"] = to_info
        t_cur, t_mod, t_best = (B.true_response(a, beta, lam, scl) for a in (avg, opt, best))
        h = v["lift_weekly_revenue"]["hdi94"]
        v["true_optimal_allocation_weekly"] = {c: float(best[i]) for i, c in enumerate(ch)}
        v["true_optimal_ratio_to_current"] = {c: float(best[i] / avg[i]) for i, c in enumerate(ch)}
        v["true_lift_of_model_allocation"] = t_mod - t_cur
        v["true_optimal_lift"] = t_best - t_cur
        v["regret_weekly_revenue"] = t_best - t_mod
        v["regret_share_of_optimal_lift"] = (t_best - t_mod) / (t_best - t_cur) if t_best > t_cur else None
        v["model_lift_over_true_lift_ratio"] = v["lift_weekly_revenue"]["mean"] / (t_mod - t_cur) if t_mod > t_cur else None
        v["true_lift_inside_model_hdi94"] = bool(h[0] <= t_mod - t_cur <= h[1])
        out[f"lo{lo_m}_hi{hi_m}"] = v
    return out


def synthetic_block():
    m, p, sp, ch = load(SYN_NC)
    gt = json.loads((ROOT / "data" / "ground_truth.json").read_text())
    beta = np.array([gt["channels"][c]["beta_original_units"] for c in ch])
    lam = np.array([gt["channels"][c]["saturation_lam"] for c in ch])
    scl = np.array([gt["channels"][c]["channel_scale_max_spend"] for c in ch])
    blk, e, avg, opt, lo, hi = budget_block(m, p, sp, ch, "synthetic")
    weekly = avg.sum()
    to_info = {}
    best = B.true_optimum(beta, lam, scl, weekly, lo, hi, avg, to_info)
    t_cur, t_mod, t_best = (B.true_response(a, beta, lam, scl) for a in (avg, opt, best))
    blk["true_check"] = {"scale_matches_ground_truth": bool(np.allclose(scl, p["scale"]))}
    blk["truth"] = {
        "label": "WELL-SPECIFIED BEST CASE: data generated by this model class; simulated, one seed (0), model fit with prior set B.",
        "true_optimal_allocation_weekly": {c: float(best[i]) for i, c in enumerate(ch)},
        "model_allocation_weekly": {c: float(opt[i]) for i, c in enumerate(ch)},
        "current_allocation_weekly": {c: float(avg[i]) for i, c in enumerate(ch)},
        "true_weekly_media_contribution": {"current": t_cur, "model_chosen": t_mod, "true_optimal": t_best},
        "true_lift_of_model_allocation": t_mod - t_cur, "true_lift_of_model_allocation_pct": (t_mod - t_cur) / t_cur,
        "true_optimal_lift": t_best - t_cur, "true_optimal_lift_pct": (t_best - t_cur) / t_cur,
        "regret_weekly_revenue": t_best - t_mod, "regret_share_of_optimal_lift": (t_best - t_mod) / (t_best - t_cur) if t_best > t_cur else None,
        "true_lift_inside_model_hdi94": bool(blk["evaluation_steady_state_weekly"]["lift_weekly_revenue"]["hdi94"][0] <= t_mod - t_cur
                                             <= blk["evaluation_steady_state_weekly"]["lift_weekly_revenue"]["hdi94"][1]),
        "max_abs_allocation_error_weekly": float(np.abs(opt - best).max()),
        "true_optimum_solver": to_info,
    }
    rev = float(m.idata.constant_data.target_data.values.mean())
    blk["wider_bounds"] = {"note": "Wider bounds move the true optimum off the single feasible corner of [0.5, 1.5] (synthetic tv is 56% of budget, "
                                   "so at [0.5, 1.5] 'cut tv, raise the rest to the cap' is the only feasible corner). Same seed-0 posterior and ground truth.",
                           **synthetic_wider(m, p, sp, ch, beta, lam, scl, rev)}
    return blk


def plots(out_real, ch, cc, tot, shares, aroas, mroas, ssroas, grid, resp, sp, avg, opt, ev_out, dates, syn, sens=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    PLOTS.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(ch))
    # 1 share
    fig, ax = plt.subplots(figsize=(7, 4))
    mean = [out_real["contribution"][c]["share_of_media"]["mean"] for c in ch]
    lo = [out_real["contribution"][c]["share_of_media"]["hdi94"][0] for c in ch]
    hi = [out_real["contribution"][c]["share_of_media"]["hdi94"][1] for c in ch]
    ax.bar(x - 0.2, mean, 0.4, yerr=[np.array(mean) - lo, np.array(hi) - mean], capsize=4, label="share of media contribution (mean, 94% HDI)")
    ax.bar(x + 0.2, [out_real["spend"][c]["spend_share"] for c in ch], 0.4, color="grey", label="share of spend")
    ax.set_xticks(x, ch); ax.legend(fontsize=8); ax.set_title("Robyn (simulated): media contribution share vs spend share")
    fig.tight_layout(); fig.savefig(PLOTS / "phase4_contribution_share.png", dpi=120); plt.close(fig)
    # 2 over time
    m_ = cc.mean(axis=0)                                              # (n, C)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.stackplot(dates, m_.T, labels=ch)
    tt = cc.sum(axis=2); band = np.quantile(tt, [0.03, 0.97], axis=0)
    ax.plot(dates, tt.mean(axis=0), "k", lw=0.8, label="total media (mean)")
    ax.fill_between(dates, band[0], band[1], color="k", alpha=0.15, label="total media 94% interval")
    ax.set_title("Weekly media contribution (revenue units), posterior mean by channel"); ax.legend(ncol=4, fontsize=7)
    fig.tight_layout(); fig.savefig(PLOTS / "phase4_contribution_over_time.png", dpi=120); plt.close(fig)
    # 3 roas
    fig, ax = plt.subplots(figsize=(7, 4))
    for off, key, lab in [(-0.27, "roas_historical_average_actual_bursty_spend", "historical average (actual bursty spend)"),
                          (0.0, "roas_steady_state_average_at_avg_weekly_spend", "steady-state average at avg spend"),
                          (0.27, "roas_marginal_at_avg_weekly_spend", "marginal at avg spend")]:
        mu = np.array([out_real[key][c]["mean"] for c in ch]); l = np.array([out_real[key][c]["hdi94"][0] for c in ch]); h = np.array([out_real[key][c]["hdi94"][1] for c in ch])
        ax.errorbar(x + off, mu, yerr=[mu - l, h - mu], fmt="o", capsize=4, label=lab)
    ax.set_xticks(x, ch); ax.set_ylabel("revenue per 1 unit spend"); ax.legend(fontsize=8); ax.axhline(0, color="k", lw=0.5)
    ax.set_title("ROAS with 94% HDI (simulated data); compare marginal with steady-state average only", fontsize=9); fig.tight_layout(); fig.savefig(PLOTS / "phase4_roas.png", dpi=120); plt.close(fig)
    # 4 curves
    fig, axes = plt.subplots(1, len(ch), figsize=(3.4 * len(ch), 3.4))
    for i, c in enumerate(ch):
        a = axes[i]; r = resp[:, :, i]; g = grid[:, i]
        lo_, hi_ = np.quantile(r, [0.03, 0.97], axis=0)
        a.fill_between(g, lo_, hi_, alpha=0.25); a.plot(g, r.mean(axis=0))
        a.axvspan(sp[:, i].min(), sp[:, i].max(), color="g", alpha=0.08)
        a.axvspan(sp[:, i].max(), g[-1], color="r", alpha=0.08)
        a.axvline(avg[i], color="k", ls="--", lw=1)
        a.text(0.98, 0.04, "red: EXTRAPOLATION\n(beyond observed max)", transform=a.transAxes, ha="right", fontsize=6, color="r")
        a.set_title(c, fontsize=9); a.set_xlabel("weekly spend")
        if i == 0: a.set_ylabel("weekly contribution (revenue)")
    fig.suptitle("Steady-state response curves: mean + 94% interval (equal-tail). Green = observed range, dashed = current average", fontsize=9)
    fig.tight_layout(); fig.savefig(PLOTS / "phase4_response_curves.png", dpi=120); plt.close(fig)
    # 5 allocation + lift
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(x - 0.2, avg, 0.4, label="current split (held constant)"); axes[0].bar(x + 0.2, opt, 0.4, label="optimized")
    axes[0].set_xticks(x, ch); axes[0].legend(); axes[0].set_title("Weekly allocation (total fixed, bounds 0.5x to 1.5x); optimized split held constant")
    axes[1].hist(ev_out["lift"], bins=50); axes[1].axvline(0, color="k")
    axes[1].set_title(f"Weekly lift per draw, P(lift>0) {B.p_label(ev_out['lift'])}", fontsize=9); axes[1].set_xlabel("revenue units per week")
    fig.tight_layout(); fig.savefig(PLOTS / "phase4_budget_allocation.png", dpi=120); plt.close(fig)
    # 6 synthetic
    t = syn["truth"]
    fig, ax = plt.subplots(figsize=(7, 4))
    sch = list(t["current_allocation_weekly"])
    xs = np.arange(len(sch))
    for off, key, lab in [(-0.27, "current_allocation_weekly", "current"), (0.0, "model_allocation_weekly", "model-chosen"), (0.27, "true_optimal_allocation_weekly", "true optimum")]:
        ax.bar(xs + off, [t[key][c] for c in sch], 0.27, label=lab)
    ax.set_xticks(xs, sch); ax.legend(); ax.set_title("Synthetic (well-specified best case): allocations")
    fig.tight_layout(); fig.savefig(PLOTS / "phase4_synthetic_validation.png", dpi=120); plt.close(fig)


def plot_sensitivity(sens, ch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ent = sens["entries"]; keys = list(ent)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    mu = np.array([ent[k]["lift_weekly_revenue"]["mean"] for k in keys])
    lo = np.array([ent[k]["lift_weekly_revenue"]["hdi94"][0] for k in keys]); hi = np.array([ent[k]["lift_weekly_revenue"]["hdi94"][1] for k in keys])
    xs = np.arange(len(keys))
    axes[0].errorbar(xs, mu, yerr=[mu - lo, hi - mu], fmt="o", capsize=4)
    axes[0].set_xticks(xs, [f"[{ent[k]['lower_mult']}, {ent[k]['upper_mult']}]x" for k in keys], rotation=30, fontsize=8)
    axes[0].set_ylabel("steady-state weekly lift (revenue units)"); axes[0].set_xlabel("bounds (x current avg weekly spend)")
    axes[0].set_title("Lift vs bounds: mean, 94% HDI (lift is set by the bound)", fontsize=9)
    w = 0.8 / len(keys)
    for j, k in enumerate(keys):
        axes[1].bar(np.arange(len(ch)) + (j - len(keys) / 2) * w + w / 2, [ent[k]["ratio_to_current"][c] for c in ch], w, label=f"[{ent[k]['lower_mult']}, {ent[k]['upper_mult']}]")
    axes[1].axhline(1, color="k", lw=0.6); axes[1].set_xticks(np.arange(len(ch)), ch, fontsize=8)
    axes[1].set_ylabel("optimised / current spend"); axes[1].legend(fontsize=7, title="bounds"); axes[1].set_title("Allocation by bounds", fontsize=9)
    fig.tight_layout(); fig.savefig(PLOTS / "phase4_bounds_sensitivity.png", dpi=120); plt.close(fig)


def main():
    warnings.filterwarnings("ignore")
    t0 = time.time()
    m, p, sp, ch = load(REAL_NC)
    dates = pd.DatetimeIndex(m.idata.constant_data.coords["date"].values)
    out_real, cc, tot, shares, aroas, mroas, ssroas = real_outputs(m, p, sp, ch)
    grid, resp = curves(p, sp, ch)
    out_real["response_curves"] = {
        "definition": "steady-state weekly contribution (revenue units) at CONSTANT weekly spend, per draw; grid 0 to 2x observed max; "
                      "beyond observed max = EXTRAPOLATION",
        "grid_weekly_spend": {c: grid[:, i].tolist() for i, c in enumerate(ch)},
        "observed_weekly_spend_range": {c: [float(sp[:, i].min()), float(sp[:, i].max())] for i, c in enumerate(ch)},
        "current_avg_weekly_spend": {c: float(sp[:, i].mean()) for i, c in enumerate(ch)},
        "mean": {c: resp[:, :, i].mean(axis=0).tolist() for i, c in enumerate(ch)},
        "hdi94_low": {c: np.quantile(resp[:, :, i], 0.03, axis=0).tolist() for i, c in enumerate(ch)},
        "hdi94_high": {c: np.quantile(resp[:, :, i], 0.97, axis=0).tolist() for i, c in enumerate(ch)},
        "band_note": "curve band = equal-tail 3%-97% per grid point (94%); scalar summaries elsewhere use arviz HDI"}
    out_real["contribution_over_time"] = {"dates": [str(d.date()) for d in dates], "total_media_mean": cc.sum(axis=2).mean(axis=0).tolist(),
                                          "by_channel_mean": {c: cc[:, :, i].mean(axis=0).tolist() for i, c in enumerate(ch)}}
    blk, e, avg, opt, lo, hi = budget_block(m, p, sp, ch, "real")
    syn = synthetic_block()
    rev = float(m.idata.constant_data.target_data.values.mean())
    sens = sensitivity_block(m, p, sp, ch, rev)
    blk["bounds_sensitivity"] = sens
    blk["evaluation_steady_state_weekly"] = B.lift_report(e, ch, rev)
    blk["current_split_held_constant_vs_observed"] = {
        "current_split_held_constant_weekly_media_contribution_mean": blk["evaluation_steady_state_weekly"]["current_split_held_constant_weekly_contribution"]["mean"],
        "observed_mean_weekly_media_contribution": float(cc.sum(axis=2).mean()),
        "note": "model-implied steady state at the mean spend exceeds the observed (bursty-spend) mean weekly media contribution; the gap is a Jensen/de-pulsing "
                "artefact of the model and must not be claimed as a gain from optimisation."}
    plots(out_real, ch, cc, tot, shares, aroas, mroas, ssroas, grid, resp, sp, avg, opt, e, dates, syn, sens)
    plot_sensitivity(sens, ch)
    out = {"phase": 4, "data": "Meta Robyn dt_simulated_weekly.csv, SIMULATED data, full 208-week fit (target_accept 0.99, seed 42)",
           "model_file": str(REAL_NC.relative_to(ROOT)), "posterior_draws": int(p["alpha"].shape[0]), "hdi": "94% HDI via arviz (ev.hdi_bounds)",
           "seed": "none used here (deterministic SLSQP; upstream fit seed 42)",
           "definitions": __import__("src.mmm.budget", fromlist=["x"]).__doc__, **out_real, "budget_optimization": blk,
           "synthetic_validation": syn,
           "caveats": ["Data is SIMULATED (Robyn example), not real company sales.",
                       "OOH and search share/ROAS HDIs are wide (weakly identified); report lift HDIs, not point lifts. The OOH lower HDI edge (about 0) is the HalfNormal floor: the data CANNOT RULE OUT ZERO for ooh.",
                       "Trend vs search trade-off (ridge) seen in Phase 3 diagnostics; shares of search and tv trade off.",
                       "Budget shifts are model-based what-ifs from observational data, not causal proof; validate with lift tests / geo experiments.",
                       "ALLOCATION AND LIFT ARE BOUND-DRIVEN: at the primary bounds [0.5x, 1.5x] four of five channels sit at the upper bound and ooh is the budget remainder (see budget_optimization.at_bound); "
                       "lift keeps rising with the cap but with diminishing gains per unit of cap, i.e. concave (see budget_optimization.bounds_sensitivity). Report the lift only as 'under a +-50% guard-rail', never as the optimal lift.",
                       "Optimised and current allocations are both evaluated as steady state (the same weekly spend held constant every week). Robyn spend is bursty (observed weekly minimum is 0 for every channel), "
                       "so the always-on pattern is extrapolated from bursty data; the clipping of bounds into the observed [min, max] only covers the spend LEVEL (max is 3-11x the mean), not the always-on pattern.",
                       "'Current' = current split held constant, not the observed bursty series: model-implied steady state at the mean spend exceeds the observed mean weekly media contribution "
                       "(see budget_optimization.current_split_held_constant_vs_observed); that gap is a model artefact, not a gain.",
                       "Lift percentages: 'of media contribution' (steady-state, current split) vs 'of mean weekly total revenue'; the base is named in each field. The % of media is not a revenue lift.",
                       "P(lift > 0): when all draws are positive it is reported as '> 0.999 (model-conditional)' (n_draws_positive / n_draws are saved); it is conditional on the model (HalfNormal beta, same adstock/saturation form) "
                       "and is the same ranking evidence that drove the selection. Lift uncertainty comes mainly from the weakly identified channels (see the widest intervals in contribution.<channel>.share_of_media).",
                       "Synthetic validation is a well-specified best case (data generated by the same model class), one seed. At [0.5, 1.5] zero regret is trivial (single feasible corner); see synthetic_validation.wider_bounds for [0.5, 2] and [0, 3]."],
           "runtime_seconds_total": round(time.time() - t0, 1)}
    (ROOT / "results" / "mmm_budget.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({"alloc": blk["optimized_allocation_weekly"], "lift": blk["evaluation_steady_state_weekly"]["lift_weekly_revenue"],
                      "syn_truth": {k: v for k, v in syn["truth"].items() if "alloc" not in k}}, indent=1))


if __name__ == "__main__":
    main()
