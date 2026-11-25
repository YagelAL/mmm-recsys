"""Phase 5: prepare Amazon Reviews 2023 (Industrial & Scientific, 5-core) for recommendation.

Design choices
- Implicit feedback: every review is one positive interaction. Ratings are ignored for
  training (kept in the processed files).
- (user, item) duplicates: keep the earliest event.
- GLOBAL time split: test = last ~10% of interactions by time, val = the ~10% before,
  train = everything before the val cut. Cuts are timestamp quantiles. The split is
  time-based (no future interactions in training), but the raw file is a 5-core computed by the dataset authors over
  the FULL 2001-2023 period, so user/item inclusion used future information (survivor
  bias), and ~12% of items first appear after the val cut.
- Light k-core (K_CORE=2) on the TRAIN part only. The raw file is already a 5-core of the
  full data, so train alone can have users/items with a single interaction; K=2 removes
  singletons only. Val/test are never filtered by k-core, only by "seen in train".
- Ids are encoded to contiguous ints from the filtered train only.
- Val/test interactions whose user or item is absent from train are dropped (no model can
  rank them); the counts are reported.
- Two protocols. "train/val/test": tuning on val (ids from train only). "trainval/test_final":
  FINAL test only. trainval = train + val (both before the test cut), K_CORE on trainval,
  ids from trainval, test filtered to trainval-known users/items. Files are separate.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/amazon2023_industrial_scientific_5core.csv"
OUT_DIR = ROOT / "data/processed/recsys"
STATS_JSON = ROOT / "results/recsys_data_stats.json"
PLOT_DIR = ROOT / "results/plots"
VAL_QUANTILE = 0.80   # val cut: first 80% of interactions (by time) are train
TEST_QUANTILE = 0.90  # test cut
K_CORE = 2
SEED = 0


def load_and_dedupe(path):
    """Read raw CSV, convert ms timestamps to int ms, keep earliest (user,item) event."""
    df = pd.read_csv(path)
    df = df.sort_values(["timestamp", "user_id", "parent_asin"], kind="stable")
    n_raw = len(df)
    df = df.drop_duplicates(["user_id", "parent_asin"], keep="first").reset_index(drop=True)
    return df.rename(columns={"parent_asin": "item_id"}), n_raw


def to_date(ts_ms):
    return pd.to_datetime(int(ts_ms), unit="ms").strftime("%Y-%m-%d %H:%M:%S")


def split_by_time(df):
    """Return train, val, test frames and the two cut timestamps (ms)."""
    val_cut = int(df["timestamp"].quantile(VAL_QUANTILE))
    test_cut = int(df["timestamp"].quantile(TEST_QUANTILE))
    train = df[df.timestamp < val_cut]
    val = df[(df.timestamp >= val_cut) & (df.timestamp < test_cut)]
    test = df[df.timestamp >= test_cut]
    return train, val, test, val_cut, test_cut


def kcore(df, k):
    """Iteratively drop users and items with fewer than k interactions."""
    while True:
        uc = df.groupby("user_id").size()
        ic = df.groupby("item_id").size()
        keep = df.user_id.map(uc).ge(k) & df.item_id.map(ic).ge(k)
        if keep.all():
            return df
        df = df[keep]


def filter_target(df, users, items):
    """Keep target rows with train-known user and item; return kept rows and drop counts."""
    cold_item = ~df.item_id.isin(items)
    cold_user = ~df.user_id.isin(users)
    kept = df[~cold_item & ~cold_user]
    info = {
        "interactions_before": int(len(df)),
        "interactions_kept": int(len(kept)),
        "dropped_cold_item_interactions": int(cold_item.sum()),
        "dropped_cold_item_distinct": int(df.loc[cold_item, "item_id"].nunique()),
        "dropped_cold_user_only_interactions": int((cold_user & ~cold_item).sum()),
        "dropped_interactions_total": int(len(df) - len(kept)),
        "dropped_pct": float(100 * (len(df) - len(kept)) / max(len(df), 1)),
    }
    return kept, info


LIMITATIONS = (
    "Raw data is a 5-core taken over the full period by the dataset authors, so user/item "
    "inclusion used future information (survivor bias); the split is time-based (no future interactions in training). "
    "About 12% of items first appear after the val cut. Test/val keep only warm users and "
    "items, so reported metrics apply to warm events only.")
LICENSE = "Copyright McAuley Lab, no explicit licence stated, research use"
README = """Files in data/processed/recsys/
TUNING protocol (ids from train only; select hyperparameters on val):
  train.parquet, val.parquet, test.parquet, user_map.csv, item_map.csv
FINAL protocol (refit on train+val, evaluate once on test_final):
  trainval.parquet, test_final.parquet, trainval_user_map.csv, trainval_item_map.csv
The two protocols use DIFFERENT integer ids. Never mix files across protocols.
test.parquet is for the tuning protocol only; report final numbers on test_final.parquet.
"""


def encode(df, umap, imap):
    out = df.copy()
    out["user"] = out.user_id.map(umap).astype("int64")
    out["item"] = out.item_id.map(imap).astype("int64")
    return out[["user", "item", "rating", "timestamp"]]


def make_plots(all_df, val_cut, test_cut, hist_len):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    dt = pd.to_datetime(all_df.timestamp, unit="ms")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(dt, bins=120, color="#4c72b0")
    ax.axvline(pd.to_datetime(val_cut, unit="ms"), color="orange", ls="--", label="val cut")
    ax.axvline(pd.to_datetime(test_cut, unit="ms"), color="red", ls="--", label="test cut")
    ax.set_yscale("log"); ax.set_xlabel("review date"); ax.set_ylabel("interactions (log)")
    ax.set_title("Interactions over time with split cuts"); ax.legend()
    fig.tight_layout(); fig.savefig(PLOT_DIR / "phase5_interactions_over_time.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(hist_len, bins=np.arange(0, min(hist_len.max(), 100) + 2), color="#55a868")
    ax.set_yscale("log"); ax.set_xlabel("train history length (capped axis at 100)")
    ax.set_ylabel("train users (log)"); ax.set_title("Train history length per user")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "phase5_history_length_hist.png", dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", default=str(RAW))
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--stats", default=str(STATS_JSON))
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    np.random.seed(SEED)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    df, n_raw = load_and_dedupe(args.raw)
    train_raw, val_raw, test_raw, val_cut, test_cut = split_by_time(df)
    train = kcore(train_raw, K_CORE)
    users = sorted(train.user_id.unique()); items = sorted(train.item_id.unique())
    umap = {u: i for i, u in enumerate(users)}; imap = {a: i for i, a in enumerate(items)}
    val, val_info = filter_target(val_raw, umap.keys(), imap.keys())
    test, test_info = filter_target(test_raw, umap.keys(), imap.keys())

    splits = {"train": encode(train, umap, imap), "val": encode(val, umap, imap),
              "test": encode(test, umap, imap)}
    for name, d in splits.items():
        d.to_parquet(out / f"{name}.parquet", index=False)
    pd.DataFrame({"user_id": users, "user": range(len(users))}).to_csv(out / "user_map.csv", index=False)
    pd.DataFrame({"item_id": items, "item": range(len(items))}).to_csv(out / "item_map.csv", index=False)

    # FINAL protocol: refit data = train + val (pre-filter), ids and k-core from trainval
    tv = kcore(pd.concat([train_raw, val_raw]), K_CORE)
    tv_users = sorted(tv.user_id.unique()); tv_items = sorted(tv.item_id.unique())
    tv_umap = {u: i for i, u in enumerate(tv_users)}; tv_imap = {a: i for i, a in enumerate(tv_items)}
    test_final, tf_info = filter_target(test_raw, tv_umap.keys(), tv_imap.keys())
    encode(tv, tv_umap, tv_imap).to_parquet(out / "trainval.parquet", index=False)
    encode(test_final, tv_umap, tv_imap).to_parquet(out / "test_final.parquet", index=False)
    pd.DataFrame({"user_id": tv_users, "user": range(len(tv_users))}).to_csv(out / "trainval_user_map.csv", index=False)
    pd.DataFrame({"item_id": tv_items, "item": range(len(tv_items))}).to_csv(out / "trainval_item_map.csv", index=False)
    (out / "README.txt").write_text(README)

    hist = splits["train"].groupby("user").size()
    tv_hist = tv.groupby("user_id").size()
    stats = {
        "source": "McAuley Lab Amazon Reviews 2023, Industrial_and_Scientific 5core rating_only, "
                  "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023",
        "license": LICENSE, "limitations": LIMITATIONS,
        "raw_rows": int(n_raw), "rows_after_dedupe": int(len(df)),
        "duplicates_removed": int(n_raw - len(df)),
        "val_cut": to_date(val_cut), "test_cut": to_date(test_cut),
        "val_cut_ms": val_cut, "test_cut_ms": test_cut,
        "time_range": [to_date(df.timestamp.min()), to_date(df.timestamp.max())],
        "k_core_train": K_CORE,
        "train_rows_before_kcore": int(len(train_raw)), "train_rows_after_kcore": int(len(train)),
        "train": {"users": len(users), "items": len(items), "interactions": int(len(train))},
        "train_sparsity": float(1 - len(train) / (len(users) * len(items))),
        "val": {**val_info, "interactions": int(len(val)), "eval_users": int(val.user_id.nunique()),
                "eval_users_before_filter": int(val_raw.user_id.nunique()),
                "items": int(val.item_id.nunique())},
        "test": {**test_info, "interactions": int(len(test)), "eval_users": int(test.user_id.nunique()),
                 "eval_users_before_filter": int(test_raw.user_id.nunique()),
                 "items": int(test.item_id.nunique())},
        "trainval_protocol": {
            "trainval_rows_before_kcore": int(len(train_raw) + len(val_raw)),
            "trainval": {"users": len(tv_users), "items": len(tv_items), "interactions": int(len(tv)),
                         "sparsity": float(1 - len(tv) / (len(tv_users) * len(tv_items)))},
            "test_final": {**tf_info, "interactions": int(len(test_final)),
                           "eval_users": int(test_final.user_id.nunique()),
                           "eval_users_before_filter": int(test_raw.user_id.nunique()),
                           "items": int(test_final.item_id.nunique())},
            "median_trainval_history_length_all_users": float(tv_hist.median()),
            "median_trainval_history_length_test_final_eval_users":
                float(tv_hist.reindex(test_final.user_id.unique()).median()),
        },
        "median_train_history_length_all_train_users": float(hist.median()),
        "median_train_history_length_test_eval_users": float(hist.reindex(splits["test"].user.unique()).median()),
        "median_train_history_length_val_eval_users": float(hist.reindex(splits["val"].user.unique()).median()),
        "seed": SEED,
    }
    Path(args.stats).parent.mkdir(parents=True, exist_ok=True)
    Path(args.stats).write_text(json.dumps(stats, indent=2))
    if not args.no_plots:
        make_plots(df, val_cut, test_cut, hist)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
