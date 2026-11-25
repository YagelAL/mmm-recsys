"""Real-ish public data for Phase 3: Meta Robyn `dt_simulated_weekly.csv` (MIT licence).

IMPORTANT: this file is itself SIMULATED data shipped with Robyn (not real company sales).
It is a public example dataset, so results are a demonstration on realistic simulated data.

Prep rules (fixed before fitting):
  channels  = spend columns tv_S, ooh_S, print_S, facebook_S, search_S. The impressions column
              facebook_I and the clicks column search_clicks_P are NOT spend: excluded.
  controls  = competitor_sales_B (max-abs scaled), newsletter (max-abs scaled), event1/event2
              dummies (string column `events`, "na" = no event), trend in [0, 1].
  newsletter: Robyn lists it as an organic variable (no media cost in the data); we treat it as
              an organic control, not a paid channel, so it cannot take credit in the media share.
  trend     = week index / (n_weeks - 1) over the FULL 208 weeks, a deterministic function of
              the calendar (no use of sales), so train/holdout/full fits use the same variable.
  max-abs scaling uses the rows passed as `scale_rows` (training weeks for the holdout fit, so
  the holdout never influences scaling); prior set B assumes max-abs-scaled controls.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "data" / "raw" / "robyn_dt_simulated_weekly.csv"
CHANNELS = ["tv_S", "ooh_S", "print_S", "facebook_S", "search_S"]
EXCLUDED_NON_SPEND = ["facebook_I", "search_clicks_P"]
SCALED_CONTROLS = ["competitor_sales_B", "newsletter"]
EVENT_DUMMIES = ["event1", "event2"]
CONTROLS = ["competitor_sales_B", "newsletter", "event1", "event2", "trend"]
TARGET = "revenue"
N_HOLDOUT = 12
SOURCE = "Meta Robyn dt_simulated_weekly.csv (github.com/facebookexperimental/Robyn), MIT licence, SIMULATED data"


def load_raw(path: Path = CSV) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["DATE"])


def prepare(raw: pd.DataFrame, scale_rows: slice | None = None) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Return (X, y, scales). X has date, channels, controls (scaled). Controls max-abs scaled on `scale_rows`."""
    n = len(raw)
    X = pd.DataFrame({"date": raw["DATE"]})
    for c in CHANNELS:
        X[c] = raw[c].astype(float)
    ev = raw["events"].astype(str)
    unknown = set(ev.unique()) - {"na"} - set(EVENT_DUMMIES)
    if unknown:
        raise ValueError(f"unexpected event labels {unknown}")
    sl = scale_rows if scale_rows is not None else slice(0, n)
    scales = {}
    for c in SCALED_CONTROLS:
        m = float(raw[c].iloc[sl].abs().max())
        scales[c] = m
        X[c] = raw[c].astype(float) / m
    for e in EVENT_DUMMIES:
        X[e] = (ev == e).astype(float)
    X["trend"] = np.arange(n) / (n - 1)
    y = raw[TARGET].astype(float)
    if X.drop(columns="date").isna().any().any() or y.isna().any():
        raise ValueError("NaN in prepared data")
    return X, y, scales


def split_holdout(X: pd.DataFrame, y: pd.Series, n_holdout: int = N_HOLDOUT):
    k = len(X) - n_holdout
    return X.iloc[:k].copy(), y.iloc[:k].copy(), X.iloc[k:].copy(), y.iloc[k:].copy()


def eda(raw: pd.DataFrame, plot_dir: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plot_dir.mkdir(parents=True, exist_ok=True)
    d = raw.set_index("DATE")
    fig, ax = plt.subplots(figsize=(10, 4))
    for c in CHANNELS:
        ax.plot(d.index, d[c].rolling(4, min_periods=1).mean(), label=c, lw=1)
    ax.set_title("Weekly spend by channel (4-week rolling mean). Simulated Robyn data"); ax.legend(ncol=5, fontsize=8)
    fig.tight_layout(); fig.savefig(plot_dir / "phase3_spend.png", dpi=120); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(d.index, d[TARGET], lw=1)
    ax.axvline(d.index[-N_HOLDOUT], color="r", ls="--", label="holdout start")
    ax.set_title("Weekly revenue (simulated Robyn data)"); ax.legend()
    fig.tight_layout(); fig.savefig(plot_dir / "phase3_revenue.png", dpi=120); plt.close(fig)
    woy = d.index.isocalendar().week.astype(int).clip(upper=52)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    d.groupby(woy)[TARGET].mean().plot(ax=axes[0]); axes[0].set_title("Mean revenue by ISO week of year (seasonality)")
    d.groupby(d.index.year)[TARGET].mean().plot.bar(ax=axes[1]); axes[1].set_title("Mean weekly revenue by year")
    fig.tight_layout(); fig.savefig(plot_dir / "phase3_seasonality.png", dpi=120); plt.close(fig)
    cols = [TARGET] + CHANNELS + SCALED_CONTROLS
    corr = d[cols].corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right"); ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im); ax.set_title("Correlation: revenue, spend, organic"); fig.tight_layout()
    fig.savefig(plot_dir / "phase3_correlations.png", dpi=120); plt.close(fig)
    tot = d[CHANNELS].sum()
    return {
        "source": SOURCE, "simulated": True, "n_weeks": int(len(d)),
        "date_first": str(d.index[0].date()), "date_last": str(d.index[-1].date()),
        "revenue": {"mean": float(d[TARGET].mean()), "min": float(d[TARGET].min()), "max": float(d[TARGET].max()),
                    "sd": float(d[TARGET].std())},
        "spend_total": {c: float(tot[c]) for c in CHANNELS},
        "spend_share": {c: float(tot[c] / tot.sum()) for c in CHANNELS},
        "share_weeks_zero_spend": {c: float((d[c] == 0).mean()) for c in CHANNELS},
        "corr_revenue_with": {c: float(corr.loc[TARGET, c]) for c in cols if c != TARGET},
        "channel_corr_matrix": {a: {b: float(corr.loc[a, b]) for b in CHANNELS} for a in CHANNELS},
        "max_abs_channel_corr_offdiag": float(max(abs(corr.loc[a, b]) for a in CHANNELS for b in CHANNELS if a != b)),
        "events": {"counts": raw["events"].value_counts().to_dict(),
                   "dates": {e: str(raw.loc[raw["events"] == e, "DATE"].iloc[0].date()) for e in EVENT_DUMMIES}},
        "excluded_non_spend_columns": EXCLUDED_NON_SPEND,
        "newsletter_treatment": "organic control, max-abs scaled (no spend meaning in the data)",
        "holdout": {"n": N_HOLDOUT, "first": str(d.index[-N_HOLDOUT].date()), "last": str(d.index[-1].date())},
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "results" / "mmm_real_eda.json"))
    p.add_argument("--plots", default=str(ROOT / "results" / "plots"))
    a = p.parse_args()
    out = eda(load_raw(), Path(a.plots))
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("n_weeks", "date_first", "date_last", "spend_share", "holdout")}, indent=1))


if __name__ == "__main__":
    main()
