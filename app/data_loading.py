"""Pure loading/table helpers for the Streamlit app. No training, no Streamlit imports."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
METRICS_JSON = ROOT / "results" / "recsys_metrics.json"
PROC = ROOT / "data" / "processed" / "recsys"
BPR_TOP10 = ROOT / "results" / "models" / "recsys" / "bpr_top10_test_final.parquet"
FINAL = "final_trainval_to_test_final"
METRICS = ("recall@10", "ndcg@10", "hitrate@10", "coverage@10")


def load_json(path):
    """Read a JSON file; raises FileNotFoundError with the path in the message."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing artifact: {path}")
    return json.loads(path.read_text())


def _fmt(m):
    """'mean [lo, hi]' for CI metrics, 'x (point)' for point metrics."""
    if "point" in m:
        return f"{m['point']:.4f} (point)"
    lo, hi = m["ci95"]
    return f"{m['mean']:.4f} [{lo:.4f}, {hi:.4f}]"


def model_table(protocol):
    """Main comparison table for one protocol dict; one row per model."""
    rows = []
    for name, v in protocol["models"].items():
        m = v["metrics"]
        rows.append({"Model": name, "n users": m["n_users"], **{k: _fmt(m[k]) for k in METRICS}})
    return pd.DataFrame(rows)


def w_sensitivity_table(protocol):
    """RecentlyPopular metrics by window W (days)."""
    rows = [{"W (days)": int(w), **{k: round(v[k], 4) for k in METRICS}}
            for w, v in protocol["w_sensitivity"].items()]
    return pd.DataFrame(rows)


def _paired_rows(block, label=None):
    rows = []
    for base, mets in block.items():
        row = {"Baseline": base} if label is None else {"BPR seed": label, "Baseline": base}
        row["n"] = mets["ndcg"]["n"]
        for key, col in (("ndcg", "dNDCG@10"), ("recall", "dRecall@10"), ("hitrate", "dHitRate@10")):
            d = mets[key]
            row[col] = f"{d['mean_diff']:.4f} [{d['ci95'][0]:.4f}, {d['ci95'][1]:.4f}]"
        row["wins/losses (NDCG)"] = f"{mets['ndcg']['wins']}/{mets['ndcg']['losses']}"
        rows.append(row)
    return rows


def paired_table(protocol):
    """BPR-MF (seed 0) minus each baseline, paired bootstrap."""
    return pd.DataFrame(_paired_rows(protocol["paired_bpr_minus"]))


def paired_seeds_table(protocol):
    """BPR seeds 1,2 minus baselines; empty frame if the protocol has none."""
    block = protocol.get("paired_bpr_seeds_1_2_minus")
    if not block:
        return pd.DataFrame()
    return pd.DataFrame([r for s, b in block.items() for r in _paired_rows(b, s)])


def seed_table(protocol):
    """BPR-MF per-seed means plus mean/min/max; empty frame if absent."""
    sr = protocol["models"]["BPR-MF"].get("seed_robustness")
    if not sr:
        return pd.DataFrame()
    rows = [{"Seed": s, **{k: round(v[k], 4) for k in METRICS}} for s, v in sr["per_seed_means"].items()]
    for stat in ("mean", "min", "max"):
        rows.append({"Seed": stat, **{k: round(sr["mean_min_max"][k][stat], 4) for k in METRICS}})
    return pd.DataFrame(rows)


def ci_method(metrics):
    """One-line description of the bootstrap used (from the JSON itself)."""
    pb = metrics.get("paired_bootstrap", {})
    return (f"Per-user mean with percentile bootstrap CI; paired differences use "
            f"{pb.get('n_boot', '?')} paired resamples (seed {pb.get('seed', '?')}, {pb.get('ci', '?')}).")


# ---- user explorer -------------------------------------------------------------------------
def load_user_data():
    """Return dict of frames: trainval, test_final, bpr_top10, user_map, item_map (str ids)."""
    for p in (PROC / "trainval.parquet", PROC / "test_final.parquet", BPR_TOP10,
              PROC / "trainval_user_map.csv", PROC / "trainval_item_map.csv"):
        if not p.exists():
            raise FileNotFoundError(f"Missing artifact: {p}")
    um = pd.read_csv(PROC / "trainval_user_map.csv")
    im = pd.read_csv(PROC / "trainval_item_map.csv", dtype={"item_id": str})
    return {
        "trainval": pd.read_parquet(PROC / "trainval.parquet"),
        "test_final": pd.read_parquet(PROC / "test_final.parquet"),
        "bpr_top10": pd.read_parquet(BPR_TOP10),
        "user_map": um,
        "item_map": im,
    }


def final_users(data):
    """Sorted DataFrame (user, user_id) of users with BPR top-10 rows in test_final."""
    u = data["bpr_top10"][["user", "user_id"]].drop_duplicates()
    return u.sort_values("user").reset_index(drop=True)


def user_history(data, user):
    """Trainval history of a user: item_id and UTC date, oldest first."""
    h = data["trainval"][data["trainval"]["user"] == user].sort_values("timestamp")
    ids = data["item_map"].set_index("item")["item_id"]
    return pd.DataFrame({
        "item_id": h["item"].map(ids).to_numpy(),
        "date": pd.to_datetime(h["timestamp"], unit="ms").dt.strftime("%Y-%m-%d").to_numpy(),
        "rating": h["rating"].to_numpy(),
    })


def user_test_items(data, user):
    """Set of item_id strings the user interacted with in test_final."""
    t = data["test_final"]
    ids = data["item_map"].set_index("item")["item_id"]
    return set(t.loc[t["user"] == user, "item"].map(ids))


def bpr_top10(data, user):
    """BPR top-10 item_ids in rank order."""
    t = data["bpr_top10"]
    return list(t[t["user"] == user].sort_values("rank")["item_id"])


def popular_top10(data, user, k=10):
    """MostPopular top-k: highest trainval counts, excluding the user's trainval items
    (same rule as the evaluation, which masks seen items)."""
    tv = data["trainval"]
    counts = np.bincount(tv["item"].to_numpy(), minlength=len(data["item_map"]))
    seen = set(tv.loc[tv["user"] == user, "item"])
    order = np.argsort(-counts, kind="stable")
    top = [i for i in order if i not in seen][:k]
    ids = data["item_map"].set_index("item")["item_id"]
    return [ids[i] for i in top]


def mark_hits(items, test_items):
    """Table rank/item_id/hit for a top-N list against the user's test items."""
    return pd.DataFrame({"rank": range(1, len(items) + 1), "item_id": items,
                         "hit": ["HIT" if i in test_items else "" for i in items]})


def find_users(users, query):
    """Users whose user_id contains the query (case-insensitive); all if query empty."""
    if not query:
        return users
    return users[users["user_id"].str.contains(query, case=False, regex=False)]


# ---- MMM pages (read-only: saved JSON + saved posterior, no refit) ---------------------------
BUDGET_JSON = ROOT / "results" / "mmm_budget.json"
REAL_FIT_JSON = ROOT / "results" / "mmm_real_fit.json"
REAL_NC = ROOT / "results" / "models" / "mmm_real_full.nc"
CHANNEL_LABEL = {"tv_S": "TV", "ooh_S": "Out-of-home", "print_S": "Print", "facebook_S": "Facebook", "search_S": "Search"}


def label(ch):
    return CHANNEL_LABEL.get(ch, ch)


def load_mmm_params(path=REAL_NC):
    """Saved posterior draws (alpha, lam, beta, T, scale) for the slider. Reads the .nc, never refits.
    The math lives in src/mmm/budget.py (posterior_params / steady_state)."""
    import xarray as xr
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing artifact: {path}")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.mmm import budget as B
    post = xr.open_dataset(path, group="posterior")
    cd = xr.open_dataset(path, group="constant_data")
    p = B.posterior_params(post, float(cd.target_scale), cd.channel_scale.values)
    channels = [str(c) for c in post["channel"].values]
    post.close(); cd.close()
    return p, channels


def predict_steady_state(spend, p):
    """Steady-state weekly media contribution for constant weekly spend per channel (C,).
    Returns dict: total {mean, hdi94} and per-channel {mean, hdi94} lists, via budget.steady_state."""
    from src.mmm import budget as B
    draws = B.steady_state(np.asarray(spend, float), p)          # (S, C)
    return {"total": B.summary(draws.sum(axis=1)), "channels": [B.summary(draws[:, i]) for i in range(draws.shape[1])]}


def spend_lift(spend, base_spend, p):
    """Predicted total minus the base split's total, per draw: {mean, hdi94, p_positive}."""
    from src.mmm import budget as B
    d = B.steady_state(np.asarray(spend, float), p).sum(axis=1) - B.steady_state(np.asarray(base_spend, float), p).sum(axis=1)
    return {**B.summary(d), "p_positive": float(np.mean(d > 0))}


def diagnostics_table(fit):
    """R-hat, ESS, divergences for the holdout and full fits (final run, from mmm_real_fit.json)."""
    rows = []
    for name, key in ((f"Full fit ({fit['final']['full_fit']['weeks']} weeks)", "full_fit"),
                      (f"Holdout fit ({fit['final']['holdout_fit']['train_weeks']} train weeks)", "holdout_fit")):
        d = fit["final"][key]["diagnostics"]
        rows.append({"Fit": name, "max R-hat": round(d["max_rhat"], 4), "min ESS bulk": round(d["min_ess_bulk"]),
                     "min ESS tail": round(d["min_ess_tail"]), "divergences": d["divergences"]})
    return pd.DataFrame(rows)


def holdout_table(fit):
    """Holdout MAPE and R2 for the MMM and the baselines (held-out weeks)."""
    h = fit["final"]["holdout_fit"]
    rows = [{"Model": "Bayesian MMM", "MAPE": round(h["holdout"]["mape"], 4), "R2": round(h["holdout"]["r2"], 3)}]
    names = {"ols_all_model_columns": "OLS, all model columns", "ols_competitor_sales_B_only": "OLS, competitor sales only",
             "same_week_last_year_t52": "Same week last year", "training_mean": "Training mean", "last_value": "Last value"}
    for k, nm in names.items():
        b = h["holdout_baselines"][k]
        rows.append({"Model": nm, "MAPE": round(b["mape"], 4), "R2": round(b["r2"], 3)})
    return pd.DataFrame(rows)


def _hdi_str(s, f="{:.3f}"):
    return f"{f.format(s['mean'])} [{f.format(s['hdi94'][0])}, {f.format(s['hdi94'][1])}]"


def _pct_str(s):
    """Fraction summary {mean, hdi94} shown as percent: 'm% [lo, hi]'."""
    return f"{100 * s['mean']:.1f}% [{100 * s['hdi94'][0]:.1f}, {100 * s['hdi94'][1]:.1f}]"


def yes_no(flag):
    return "Yes" if flag else "No"


def holdout_statement(fit):
    """Sentence on how the MMM ranks against the baselines on holdout MAPE, computed from the JSON."""
    h = fit["final"]["holdout_fit"]
    mmm = h["holdout"]["mape"]
    better = [k for k, b in h["holdout_baselines"].items() if b["mape"] < mmm]
    if not better:
        return "The Bayesian MMM has the lowest holdout MAPE of the models listed."
    names = {"ols_all_model_columns": "OLS on the same columns", "ols_competitor_sales_B_only": "OLS on competitor sales only",
             "same_week_last_year_t52": "same week last year", "training_mean": "the training mean", "last_value": "the last value"}
    return "On holdout MAPE these baselines are better than the Bayesian MMM: " + ", ".join(names.get(k, k) for k in better) + "."


def widest_channel_statement(bud, hdi):
    """Which channel share has the widest interval (computed), as a sentence."""
    sh = {c: bud["contribution"][c]["share_of_media"]["hdi94"] for c in bud["channels"]}
    w = max(sh, key=lambda c: sh[c][1] - sh[c][0])
    return f"The widest {hdi} share interval belongs to {label(w)}."


def spend_burstiness_statement(bud):
    """Counts channels with zero-spend weeks from the saved observed ranges."""
    rng = bud["response_curves"]["observed_weekly_spend_range"]
    z = sum(1 for c in rng if rng[c][0] == 0)
    return f"Weekly spend is bursty ({z} of {len(rng)} channels have weeks with zero spend), which shows up as spikes in the contributions."


def lift_vs_cap_statement(bud, lo_mult):
    """Describes lift vs upper cap at fixed lower bound, from bounds_sensitivity entries (computed)."""
    pts = sorted((e["upper_mult"], e["lift_weekly_revenue"]["mean"]) for e in bud["budget_optimization"]["bounds_sensitivity"]["entries"].values()
                 if e["lower_mult"] == lo_mult)
    if len(pts) < 3:
        return "Lift depends on the cap (table below)."
    slopes = [(y2 - y1) / (x2 - x1) for (x1, y1), (x2, y2) in zip(pts, pts[1:])]
    if all(s2 <= s1 for s1, s2 in zip(slopes, slopes[1:])):
        return "Lift grows with the cap but with diminishing returns per unit of cap (table below)."
    return "Lift depends on the cap, and not with steadily diminishing returns (table below)."


def recsys_caption(metrics):
    """Caption for the recommender headline table, all values read from recsys_metrics.json."""
    protos = metrics["protocols"]
    fin = protos[FINAL]
    parts = []
    ties = []
    for key, short in (("validation_train_to_val", "validation"), ("secondary_train_to_test", "secondary")):
        if key not in protos:
            continue
        rp = next(b for b in protos[key]["paired_bpr_minus"] if b.startswith("RecentlyPopular"))
        lo, hi = protos[key]["paired_bpr_minus"][rp]["ndcg"]["ci95"]
        ties.append((short, lo <= 0 <= hi))
    if ties:
        tied = [s for s, t in ties if t]
        if len(tied) == len(ties):
            parts.append(f"On the {' and '.join(tied)} windows BPR-MF and RecentlyPopular are statistical ties "
                         "(paired NDCG@10 difference CIs include 0).")
        else:
            parts.append("Paired NDCG@10 CIs vs RecentlyPopular include 0 on: " + (", ".join(tied) or "no earlier window") + ".")
    rp_name = next(n for n in fin["models"] if n.startswith("RecentlyPopular"))
    sec = protos.get("secondary_train_to_test")
    if sec:
        rp_s, rp_f = sec["models"][rp_name]["metrics"]["ndcg@10"]["mean"], fin["models"][rp_name]["metrics"]["ndcg@10"]["mean"]
        margin = fin["models"]["BPR-MF"]["metrics"]["ndcg@10"]["mean"] - rp_f
        parts.append(f"Part of the final margin comes from RecentlyPopular getting worse on the later window "
                     f"(NDCG@10 {rp_s:.4f} on the secondary window, {rp_f:.4f} on final; the drop is {100 * (rp_s - rp_f) / margin:.0f}% of the final margin).")
    sr = fin["models"]["BPR-MF"].get("seed_robustness")
    if sr:
        nd = sr["mean_min_max"]["ndcg@10"]
        parts.append(f"The BPR-MF row is tuning seed 0; over {len(sr['seeds'])} seeds NDCG@10 is mean {nd['mean']:.4f}, range [{nd['min']:.4f}, {nd['max']:.4f}] (n={len(sr['seeds'])} seeds).")
    return " ".join(parts)


def contribution_table(b):
    """Share of media contribution and of total revenue (mean [94% HDI]) per channel."""
    return pd.DataFrame([{"Channel": label(c), "Share of media contribution": _pct_str(b["contribution"][c]["share_of_media"]),
                          "Share of total revenue": _pct_str(b["contribution"][c]["share_of_total_revenue"])}
                         for c in b["channels"]])


def roas_table(b):
    """Historical / steady-state average / marginal ROAS (mean [94% HDI]) per channel."""
    k = ("roas_historical_average_actual_bursty_spend", "roas_steady_state_average_at_avg_weekly_spend", "roas_marginal_at_avg_weekly_spend")
    return pd.DataFrame([{"Channel": label(c), "Historical average ROAS": _hdi_str(b[k[0]][c], "{:.2f}"),
                          "Steady-state average ROAS": _hdi_str(b[k[1]][c], "{:.2f}"),
                          "Marginal ROAS": _hdi_str(b[k[2]][c], "{:.2f}")} for c in b["channels"]])


def sensitivity_table(b):
    """Bounds sensitivity: one row per bounds setting; allocation is bound-driven."""
    rows = []
    for e in b["budget_optimization"]["bounds_sensitivity"]["entries"].values():
        l, pc, pr = e["lift_weekly_revenue"], e["lift_pct_of_current_media_contribution"], e["lift_pct_of_mean_weekly_total_revenue"]
        rows.append({"Bounds (x current avg)": f"[{e['lower_mult']}, {e['upper_mult']}]",
                     "Lift per week (revenue)": f"{l['mean']:,.0f} [{l['hdi94'][0]:,.0f}, {l['hdi94'][1]:,.0f}]",
                     "Lift % of media": f"{100*pc['mean']:.1f}% [{100*pc['hdi94'][0]:.1f}, {100*pc['hdi94'][1]:.1f}]",
                     "Lift % of total revenue": f"{100*pr['mean']:.1f}% [{100*pr['hdi94'][0]:.1f}, {100*pr['hdi94'][1]:.1f}]",
                     "P(lift > 0)": l["p_lift_positive_reported"],
                     "Channels at upper bound": sum(v == "upper" for v in e["at_bound"].values())})
    return pd.DataFrame(rows)


def allocation_table(b):
    """Current vs optimizer allocation at the primary bounds, weekly spend per channel."""
    bo = b["budget_optimization"]
    return pd.DataFrame([{"Channel": label(c), "Current avg weekly spend": round(bo["current_allocation_weekly"][c]),
                          "Optimized weekly spend": round(bo["optimized_allocation_weekly"][c]),
                          "Ratio to current": round(bo["optimized_vs_current_ratio"][c], 2), "At bound": bo["at_bound"][c]}
                         for c in b["channels"]])


def curve_frame(b, ch):
    """Response curve of one channel from the saved grid: spend, mean, lo, hi, extrapolation flag."""
    rc = b["response_curves"]
    x = np.array(rc["grid_weekly_spend"][ch])
    return pd.DataFrame({"spend": x, "mean": rc["mean"][ch], "lo": rc["hdi94_low"][ch], "hi": rc["hdi94_high"][ch],
                         "extrapolation": x > rc["observed_weekly_spend_range"][ch][1]})


# ---- facts read from saved JSON (no hard-coded numbers in page text) ---------------------------
STATS_JSON = ROOT / "results" / "recsys_data_stats.json"


def hdi_pct(b):
    """'94%' parsed from the budget JSON's own 'hdi' field."""
    m = re.search(r"(\d+)%", b.get("hdi", ""))
    return m.group(1) + "%" if m else "credible"


def run_facts(fit, bud):
    """Sampler settings, week counts, channel count and primary bounds, all read from the JSON."""
    f, s = fit["final"], fit["sampler"]
    weeks, train = f["full_fit"]["weeks"], f["holdout_fit"]["train_weeks"]
    lo, hi = primary_bounds(bud)
    bo = bud["budget_optimization"]
    upper = [c for c in bud["channels"] if bo["at_bound"][c] == "upper"]
    interior = [c for c in bud["channels"] if bo["at_bound"][c] == "interior"]
    shares = {c: bud["contribution"][c]["share_of_media"] for c in bud["channels"]}
    low_c = min(shares, key=lambda c: shares[c]["hdi94"][0])
    wide = sorted(shares, key=lambda c: shares[c]["hdi94"][1] - shares[c]["hdi94"][0], reverse=True)[:2]
    return {"chains": s["chains"], "draws": s["draws"], "total_draws": bud["posterior_draws"], "tune": s["tune"],
            "target_accept": f["target_accept"], "seed": fit["seed"], "weeks": weeks, "train_weeks": train,
            "holdout_weeks": weeks - train, "n_channels": len(bud["channels"]), "lo": lo, "hi": hi,
            "n_upper": len(upper), "interior": [label(c) for c in interior], "hdi": hdi_pct(bud),
            "low_edge_channel": label(low_c), "low_edge": shares[low_c]["hdi94"][0],
            "widest": [label(c) for c in wide], "source": re.sub(r",?\s*SIMULATED data", "", fit["source"])}


def primary_bounds(bud):
    """(lower_mult, upper_mult) of the primary optimizer bounds, parsed from budget_optimization.bounds_rule
    (e.g. '[0.5x, 1.5x] of current average ...'); bounds_weekly holds the clipped per-channel values."""
    bo = bud["budget_optimization"]
    m = re.match(r"\s*\[([\d.]+)x,\s*([\d.]+)x\]", bo.get("bounds_rule", ""))
    if not m:
        raise ValueError(f"cannot parse bounds_rule: {bo.get('bounds_rule')!r}")
    return float(m.group(1)), float(m.group(2))


def contribution_over_time_frame(bud):
    """Long frame (date, Channel, contribution) of weekly posterior-mean contribution per channel, from the JSON."""
    c = bud["contribution_over_time"]
    return pd.DataFrame([{"date": pd.Timestamp(d), "Channel": label(ch), "contribution": v}
                         for ch, vals in c["by_channel_mean"].items() for d, v in zip(c["dates"], vals)])


def home_notes():
    """Dataset licence lines for the home page, from the saved JSON files (licence status only)."""
    return load_json(REAL_FIT_JSON)["licence"], load_json(STATS_JSON)["license"]
