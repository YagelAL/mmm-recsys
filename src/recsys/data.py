"""Load a recsys protocol (fit set + target set + id maps). Never mixes protocols."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data/processed/recsys"
STATS = json.loads((ROOT / "results/recsys_data_stats.json").read_text())

# name -> (fit file, target file, id-map prefix, cut timestamp (ms) = end of fit period)
PROTOCOLS = {
    "tune": ("train", "val", "", STATS["val_cut_ms"]),               # fit train, eval val
    "final": ("trainval", "test_final", "trainval_", STATS["test_cut_ms"]),  # fit trainval, eval test_final
    "secondary": ("train", "test", "", STATS["val_cut_ms"]),         # fit train, eval test
}


class Protocol:
    """fit/target frames (user,item,timestamp), catalog size, eval users, id maps."""

    def __init__(self, name):
        fit_f, tgt_f, prefix, self.cut_ms = PROTOCOLS[name]
        self.name = name
        self.fit = pd.read_parquet(D / f"{fit_f}.parquet")
        self.target = pd.read_parquet(D / f"{tgt_f}.parquet")
        self.user_ids = pd.read_csv(D / f"{prefix}user_map.csv")["user_id"].to_numpy()
        self.item_ids = pd.read_csv(D / f"{prefix}item_map.csv")["item_id"].to_numpy()
        self.n_users, self.n_items = len(self.user_ids), len(self.item_ids)
        self.eval_users = np.sort(self.target["user"].unique())
        # sorted keys user*n_items+item for fast membership tests
        self.fit_keys = np.sort(self.fit["user"].to_numpy() * self.n_items + self.fit["item"].to_numpy())
        self.target_keys = np.sort(self.target["user"].to_numpy() * self.n_items + self.target["item"].to_numpy())
        # CSR of the fitting set, used to exclude already-seen items
        order = np.argsort(self.fit["user"].to_numpy(), kind="stable")
        self.fit_items = self.fit["item"].to_numpy()[order]
        self.fit_indptr = np.concatenate([[0], np.cumsum(np.bincount(self.fit["user"], minlength=self.n_users))])
