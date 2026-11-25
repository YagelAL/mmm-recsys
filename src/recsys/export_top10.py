"""Regenerate the BPR top-10 file read by the dashboard from the saved final embeddings.

Run: .venv/bin/python -m src.recsys.export_top10 [out_path]
Default out_path is a temp-style file next to the original; the original is never overwritten here.
Same recommendation rule as evaluation: score = U @ I.T + b, seen (trainval) items masked, top-10.
"""
import sys

import numpy as np
import pandas as pd
import torch

from .data import ROOT, Protocol
from .pseudonym import pseudonyms
from .evaluate import K, recommend

MODEL_DIR = ROOT / "results/models/recsys"


def build_top10(proto, user_emb, item_emb, bias):
    """DataFrame (user, user_id, rank, item, item_id) of the top-10 for every evaluated user."""
    U, I, b = (torch.from_numpy(a) for a in (user_emb, item_emb, bias))
    with torch.no_grad():
        top = recommend(lambda u: U[torch.as_tensor(u)] @ I.T + b, proto.eval_users, proto)
    users = np.repeat(proto.eval_users, K)
    items = top.reshape(-1)
    return pd.DataFrame({"user": users, "user_id": pseudonyms(users), "rank": np.tile(np.arange(1, K + 1), len(proto.eval_users)),
                         "item": items, "item_id": proto.item_ids[items]})


def main(out):
    ld = lambda n: np.load(MODEL_DIR / f"bpr_{n}.npy")
    df = build_top10(Protocol("final"), ld("user_emb"), ld("item_emb"), ld("item_bias"))
    df.to_parquet(out, index=False)
    print(f"wrote {out} ({len(df)} rows)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else MODEL_DIR / "bpr_top10_test_final.regen.parquet")
