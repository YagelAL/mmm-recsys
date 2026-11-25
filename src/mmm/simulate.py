"""Synthetic weekly marketing data with planted ground truth (Phase 1).

The data-generating process (DGP) mirrors pymc_marketing 1.3.0 `MMM`
(GeometricAdstock + LogisticSaturation, adstock first, default scaling), read from
its source, so "true value inside the 94% HDI" is a fair comparison in Phase 2:

  Channel scaling : x_c = spend_c / max_t(spend_c)   (max-abs, per channel;
                    mmm.py `_compute_scales`, DataDerivedScaling("max"))
  Adstock         : a_t = sum_{k=0}^{L-1} w_k x_{t-k},  w_k = alpha^k / sum_j alpha^j
                    (transformers.geometric_adstock, normalize=True is the MMM
                    default, mode After, zeros before week 0; L = L_MAX = 8)
  Saturation      : s_t = beta * (1 - exp(-lam a_t)) / (1 + exp(-lam a_t))
                    (LogisticSaturation: beta * logistic_saturation(a, lam))
  Target scaling  : T = max_t(sales); the model fits y/T (DataDerivedScaling "max").
  Mean (scaled)   : mu_t = intercept + sum_c s_{c,t} + sum_j gamma_j * control_{j,t}
                    + sum_k [g_sin_k sin(2 pi k d_t/365.25) + g_cos_k cos(2 pi k d_t/365.25)]
                    with d_t = day of year of the week's date (fourier.py, YearlyFourier).
                    Controls are used raw (unscaled) by the MMM.
  Likelihood      : y/T ~ Normal(mu_t, sigma)   (default Normal likelihood)

Controls: `price_index` (promo/price index) and `trend` (t/(n-1) in [0,1], a linear
trend passed as a control column, as Phase 2 will do).

Parameters are chosen in original sales units and divided by T to give the model's
parameter space (intercept, beta, gamma_control, gamma_fourier, sigma are all
"scaled by T"; alpha and lam are unchanged because the channel scale is max-abs).
Channel contribution in original units = beta*sat(...) * T, matching the model's
`channel_contribution` times target_scale.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CHANNELS = ["search", "social", "display", "tv"]
N_WEEKS = 156
START = "2022-01-03"  # a Monday, weekly freq W-MON
L_MAX = 8
N_FOURIER = 2
DAYS_IN_YEAR = 365.25

# Planted parameters. beta/intercept/etc. in ORIGINAL sales units (divided by T later).
ALPHA = {"search": 0.20, "social": 0.40, "display": 0.30, "tv": 0.70}
LAM = {"search": 3.0, "social": 1.5, "display": 6.0, "tv": 2.0}
BETA_RAW = {"search": 30000.0, "social": 12000.0, "display": 9000.0, "tv": 26000.0}
SPEND_SCALE = {"search": 5000.0, "social": 2000.0, "display": 1500.0, "tv": 20000.0}
INTERCEPT_RAW = 40000.0
TREND_TOTAL_RAW = 9000.0     # sales gained over the full period via trend
PRICE_EFFECT_RAW = -7000.0   # per unit of price_index
FOURIER_RAW = {"sin": [5000.0, -1500.0], "cos": [3000.0, 1000.0]}
NOISE_SD_RAW = 2500.0


def make_spend(rng: np.random.Generator) -> pd.DataFrame:
    """Spend per channel: own scales, shared latent factor, seasonality, off periods."""
    t = np.arange(N_WEEKS)
    common = np.convolve(rng.normal(size=N_WEEKS + 7), np.ones(8) / 8, "valid")[:N_WEEKS]
    common = (common - common.mean()) / common.std()
    season = np.sin(2 * np.pi * t / 52.18)
    spend = {}
    for c, weight in zip(CHANNELS, [0.5, 0.6, 0.3, 0.2]):
        z = weight * common + np.sqrt(1 - weight**2) * rng.normal(size=N_WEEKS)
        level = np.exp(0.35 * z)
        if c == "search":
            level = level * (1 + 0.25 * season)
        if c == "tv":  # flighting: bursts of 4-8 weeks, then pauses
            level = level * flights(rng)
        if c == "social":  # flat low spend for the first 20 weeks
            level[:20] = level[:20].mean() * 0.5
        spend[c] = SPEND_SCALE[c] * level
    df = pd.DataFrame(spend)
    df.loc[60:67, "display"] = 0.0     # display off for 8 weeks
    df.loc[100:105, "search"] = 0.0    # search paused 6 weeks
    df.loc[120:131, "social"] = df.loc[120, "social"]  # social flat for 12 weeks
    return df


def flights(rng: np.random.Generator) -> np.ndarray:
    """Binary-ish on/off flighting pattern (off = 5% of normal) for TV."""
    out, on = [], True
    while len(out) < N_WEEKS:
        out += [1.0 if on else 0.05] * int(rng.integers(4, 9))
        on = not on
    return np.array(out[:N_WEEKS])


def geometric_adstock_np(x: np.ndarray, alpha: float, l_max: int = L_MAX) -> np.ndarray:
    """Trailing normalized geometric adstock (same as transformers.geometric_adstock)."""
    w = alpha ** np.arange(l_max)
    w = w / w.sum()
    return np.convolve(x, w)[: len(x)]


def logistic_saturation_np(x: np.ndarray, lam: float) -> np.ndarray:
    """(1 - exp(-lam x)) / (1 + exp(-lam x))."""
    return (1 - np.exp(-lam * x)) / (1 + np.exp(-lam * x))


def fourier_terms(dates: pd.DatetimeIndex) -> np.ndarray:
    """Columns [sin_1..sin_K, cos_1..cos_K] as in YearlyFourier (day of year / 365.25)."""
    p = dates.day_of_year.to_numpy() / DAYS_IN_YEAR
    k = np.arange(1, N_FOURIER + 1)
    return np.concatenate([np.sin(2 * np.pi * p[:, None] * k), np.cos(2 * np.pi * p[:, None] * k)], 1)


def simulate(seed: int) -> tuple[pd.DataFrame, dict]:
    """Return the data frame and the ground-truth dict."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(START, periods=N_WEEKS, freq="W-MON")
    spend = make_spend(rng)
    price = np.clip(rng.normal(0, 0.5, N_WEEKS), -1.2, 1.2)  # promo/price index
    trend = np.arange(N_WEEKS) / (N_WEEKS - 1)

    # Channel contributions (original units)
    contrib, x_scaled = {}, {}
    for c in CHANNELS:
        x_scaled[c] = spend[c].to_numpy() / spend[c].max()
        a = geometric_adstock_np(x_scaled[c], ALPHA[c])
        contrib[c] = BETA_RAW[c] * logistic_saturation_np(a, LAM[c])

    four = fourier_terms(dates)
    four_coef = np.array(FOURIER_RAW["sin"] + FOURIER_RAW["cos"])
    seasonality = four @ four_coef
    trend_c = TREND_TOTAL_RAW * trend
    price_c = PRICE_EFFECT_RAW * price
    noise = rng.normal(0, NOISE_SD_RAW, N_WEEKS)
    sales = INTERCEPT_RAW + sum(contrib.values()) + seasonality + trend_c + price_c + noise

    df = pd.DataFrame({"date": dates, "sales": sales, **{c: spend[c] for c in CHANNELS},
                       "price_index": price, "trend": trend})
    return df, ground_truth(df, contrib, seasonality, trend_c, price_c, seed, noise)


def ground_truth(df, contrib, seasonality, trend_c, price_c, seed, noise) -> dict:
    """True parameters (model space = raw / T) and per-channel contribution totals."""
    T = float(df["sales"].max())
    total_media = sum(v.sum() for v in contrib.values())
    channels = {}
    for c in CHANNELS:
        tot = float(contrib[c].sum())
        channels[c] = {
            "adstock_alpha": ALPHA[c], "saturation_lam": LAM[c],
            "saturation_beta": BETA_RAW[c] / T, "beta_original_units": BETA_RAW[c],
            "channel_scale_max_spend": float(df[c].max()),
            "total_contribution": tot,
            "share_of_media_contribution": tot / float(total_media),
            "share_of_total_sales": tot / float(df["sales"].sum()),
        }
    return {
        "seed": seed, "n_weeks": N_WEEKS, "l_max": L_MAX, "n_fourier": N_FOURIER,
        "target_scale_T": T,
        "note": "model-space values = original units / T; alpha, lam unscaled",
        "intercept": INTERCEPT_RAW / T, "intercept_original_units": INTERCEPT_RAW,
        "gamma_control": {"price_index": PRICE_EFFECT_RAW / T, "trend": TREND_TOTAL_RAW / T},
        "gamma_fourier": {
            **{f"sin_{k+1}": v / T for k, v in enumerate(FOURIER_RAW["sin"])},
            **{f"cos_{k+1}": v / T for k, v in enumerate(FOURIER_RAW["cos"])}},
        "sigma": NOISE_SD_RAW / T,
        "realized_noise_sd": float(np.std(noise, ddof=1)),
        "realized_noise_sd_scaled": float(np.std(noise, ddof=1)) / T,
        "channels": channels,
        "total_media_contribution": float(total_media),
        "total_sales": float(df["sales"].sum()),
        "baseline_share_of_total_sales": 1 - float(total_media) / float(df["sales"].sum()),
        "component_totals": {"seasonality": float(seasonality.sum()),
                             "trend": float(trend_c.sum()), "price": float(price_c.sum())},
        "weekly_channel_contribution": {c: v.tolist() for c, v in contrib.items()},
    }


def save_plots(df: pd.DataFrame, truth: dict, outdir: Path) -> None:
    """Spend, sales, and stacked planted contributions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(CHANNELS), 1, figsize=(10, 8), sharex=True)
    for ax, c in zip(axes, CHANNELS):
        ax.plot(df["date"], df[c], lw=1); ax.set_ylabel(c)
    axes[0].set_title("Weekly spend per channel (own axis each)")
    fig.tight_layout(); fig.savefig(outdir / "phase1_spend.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df["date"], df["sales"], color="k", lw=1)
    ax.set(title="Weekly sales (synthetic)", ylabel="sales")
    fig.tight_layout(); fig.savefig(outdir / "phase1_sales.png", dpi=120); plt.close(fig)

    wc = truth["weekly_channel_contribution"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.stackplot(df["date"], [wc[c] for c in CHANNELS], labels=CHANNELS)
    ax.set(title="Planted channel contributions (stacked, original units)", ylabel="sales")
    ax.legend(loc="upper left"); fig.tight_layout()
    fig.savefig(outdir / "phase1_contributions.png", dpi=120); plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(ROOT / "data" / "synthetic_mmm.csv"))
    parser.add_argument("--truth", default=str(ROOT / "data" / "ground_truth.json"))
    parser.add_argument("--plots", default=str(ROOT / "results" / "plots"))
    args = parser.parse_args()
    df, truth = simulate(args.seed)
    for p in (Path(args.out), Path(args.truth)):
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            (ROOT / "backups").mkdir(exist_ok=True)
            (ROOT / "backups" / f"{p.name}.bak").write_bytes(p.read_bytes())
    df.to_csv(args.out, index=False)
    Path(args.truth).write_text(json.dumps(truth, indent=2))
    save_plots(df, truth, Path(args.plots))
    for c, v in truth["channels"].items():
        print(c, round(v["share_of_media_contribution"], 4), round(v["share_of_total_sales"], 4))
    print("T", truth["target_scale_T"], "min sales", df["sales"].min())


if __name__ == "__main__":
    main()
