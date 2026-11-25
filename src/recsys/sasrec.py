"""SASRec (self-attentive sequential recommender) in PyTorch, protocol of PROTOCOL.md 2026-11-25.

Sequences come from a Protocol's fit frame only (ts < cut). Item ids are shifted by +1 (0 = pad).
Training window = last max_len+1 items per user (input = first max_len, target = next item at every
position, so absolute positions match scoring). Scoring input = the last max_len items.
Loss = full-softmax cross-entropy over the real items, only at positions whose input item is real
(and whose target is real), as in original SASRec: a user with n real items gives n-1 targets, so the
first item is never predicted from an empty (all-pad) context.
Determinism: manual seeds, shuffling generator, use_deterministic_algorithms, cudnn flags;
on CUDA the env var CUBLAS_WORKSPACE_CONFIG must be set (e.g. ":4096:8") before the process starts.
"""
import copy
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .evaluate import per_user_metrics, recommend

BATCH = 256


def pick_device():
    """cuda if available, else cpu (never mps: not deterministic enough)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_determinism(seed, device):
    """Seed everything and force deterministic kernels. Returns the shuffling generator."""
    if device.type == "cuda" and not os.environ.get("CUBLAS_WORKSPACE_CONFIG"):
        raise RuntimeError('set CUBLAS_WORKSPACE_CONFIG=":4096:8" before starting Python on CUDA')
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return torch.Generator().manual_seed(seed)


def build_sequences(proto, length):
    """[n_users, length] long tensor of each user's last `length` fit items (+1, pad 0), left-padded.

    Order is (timestamp, item idx) so ties are broken deterministically. Rows with ts >= cut are dropped
    (the fit frame already ends at the cut; this is a guard).
    """
    fit = proto.fit[proto.fit["timestamp"] < proto.cut_ms]
    u, it, ts = fit["user"].to_numpy(), fit["item"].to_numpy(), fit["timestamp"].to_numpy()
    order = np.lexsort((it, ts, u))                       # last key = primary: user, then ts, then item
    u, it = u[order], it[order]
    counts = np.bincount(u, minlength=proto.n_users)
    ends = np.cumsum(counts)
    from_end = np.arange(len(u)) - np.repeat(ends - counts, counts)       # 0-based position within user
    from_end = np.repeat(counts, counts) - 1 - from_end                   # 0 = most recent
    keep = from_end < length
    seq = np.zeros((proto.n_users, length), dtype=np.int64)
    seq[u[keep], length - 1 - from_end[keep]] = it[keep] + 1
    return torch.from_numpy(seq)


class Block(torch.nn.Module):
    """Pre-LN transformer block with causal self-attention that also ignores pad keys."""

    def __init__(self, hidden, heads, dropout):
        super().__init__()
        assert hidden % heads == 0
        self.heads = heads
        self.ln1, self.ln2 = torch.nn.LayerNorm(hidden), torch.nn.LayerNorm(hidden)
        self.qkv, self.proj = torch.nn.Linear(hidden, 3 * hidden), torch.nn.Linear(hidden, hidden)
        self.ff = torch.nn.Sequential(torch.nn.Linear(hidden, 4 * hidden), torch.nn.GELU(),
                                      torch.nn.Linear(4 * hidden, hidden))
        self.drop = torch.nn.Dropout(dropout)

    def forward(self, x, allowed):
        B, L, H = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.heads, H // self.heads).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(H // self.heads)
        att = self.drop(att.masked_fill(~allowed, float("-inf")).softmax(-1))
        x = x + self.drop(self.proj((att @ v).transpose(1, 2).reshape(B, L, H)))
        return x + self.drop(self.ff(self.ln2(x)))


class SASRec(torch.nn.Module):
    def __init__(self, n_items, hidden, layers, heads, dropout, max_len):
        super().__init__()
        self.n_items, self.max_len = n_items, max_len
        self.item = torch.nn.Embedding(n_items + 1, hidden, padding_idx=0)   # also the tied output matrix
        self.pos = torch.nn.Embedding(max_len, hidden)
        self.blocks = torch.nn.ModuleList(Block(hidden, heads, dropout) for _ in range(layers))
        self.ln, self.drop = torch.nn.LayerNorm(hidden), torch.nn.Dropout(dropout)
        torch.nn.init.normal_(self.item.weight, std=0.02); torch.nn.init.normal_(self.pos.weight, std=0.02)
        with torch.no_grad():
            self.item.weight[0].zero_()

    def encode(self, seq):
        """seq [B, L<=max_len] (0 = pad, left-padded) -> hidden states [B, L, hidden]."""
        B, L = seq.shape
        x = self.drop(self.item(seq) + self.pos(torch.arange(L, device=seq.device)))
        causal = torch.ones(L, L, dtype=torch.bool, device=seq.device).tril()
        allowed = causal[None] & (seq != 0)[:, None, :]
        allowed = (allowed | torch.eye(L, dtype=torch.bool, device=seq.device)[None])[:, None]  # no empty rows
        for b in self.blocks:
            x = b(x, allowed)
        return self.ln(x)

    def logits(self, h):
        """Tied output embedding, real items only (pad column dropped): [..., n_items]."""
        return h @ self.item.weight[1:].T


def target_mask(inp, tgt):
    """Positions that train: real input item AND real target (n real items -> n-1 targets)."""
    return (inp != 0) & (tgt != 0)


def seq_loss(model, inp, tgt):
    """Mean full-softmax CE over positions with a real input item and a real target."""
    h = model.encode(inp)
    valid = target_mask(inp, tgt)
    return F.cross_entropy(model.logits(h[valid]), tgt[valid] - 1)


def make_score_fn(model, proto, device, batch=2048, seqs=None):
    """score_fn(users) -> CPU float [len(users), n_items] for evaluate.recommend (pad column dropped).

    `seqs` = precomputed build_sequences(proto, model.max_len) (cache across epochs; speed only)."""
    if seqs is None:
        seqs = build_sequences(proto, model.max_len)

    def score_fn(users):
        model.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(users), batch):
                x = seqs[torch.as_tensor(users[s:s + batch])].to(device)
                out.append(model.logits(model.encode(x)[:, -1]).float().cpu())
        return torch.cat(out)
    return score_fn


def val_ndcg(model, proto, device, seqs=None):
    tk = recommend(make_score_fn(model, proto, device, seqs=seqs), proto.eval_users, proto)
    return float(per_user_metrics(tk, proto.eval_users, proto.target_keys, proto.n_items)["ndcg"].mean())


def fit(proto, hp, seed, device, max_epochs, val_proto=None, patience=5, wall_cap_s=None):
    """Train SASRec on proto.fit. hp keys: hidden, layers, heads, dropout, lr, weight_decay, max_len.

    With val_proto: evaluate val NDCG@10 every epoch, early-stop after `patience` epochs without
    improvement (or when wall_cap_s is exceeded) and return the best epoch's weights.
    Without: train exactly max_epochs. Returns (model, info); info has history [(epoch, ndcg, seconds)].
    """
    gen = set_determinism(seed, device)
    model = SASRec(proto.n_items, hp["hidden"], hp["layers"], hp["heads"], hp["dropout"], hp["max_len"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    seqs = build_sequences(proto, hp["max_len"] + 1)
    seqs = seqs[(seqs != 0).sum(1) >= 2].to(device)       # need at least one (input, target) pair
    val_seqs = build_sequences(val_proto, hp["max_len"]) if val_proto is not None else None   # built once
    t0 = time.time(); best, best_ep, best_state, bad, hist, capped = -1.0, 0, None, 0, [], False
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(seqs), generator=gen).to(device)
        for s in range(0, len(seqs), BATCH):
            b = seqs[perm[s:s + BATCH]]
            loss = seq_loss(model, b[:, :-1], b[:, 1:])
            opt.zero_grad(); loss.backward(); opt.step()
        if val_proto is not None:
            nd = val_ndcg(model, val_proto, device, val_seqs)
            hist.append((ep, nd, time.time() - t0))
            if nd > best:
                best, best_ep, bad = nd, ep, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
            if wall_cap_s and time.time() - t0 > wall_cap_s:
                capped = True
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"best_epoch": best_ep if val_proto is not None else max_epochs, "val_ndcg": best,
                   "epochs_run": ep, "fit_seconds": time.time() - t0, "hit_wall_cap": capped, "history": hist}


def subsample_protocol(proto, max_users, seed=0):
    """DEBUG ONLY: copy of proto restricted to a random user subset (same id space). Never for real runs."""
    rng = np.random.default_rng(seed)
    keep = np.sort(rng.choice(proto.n_users, min(max_users, proto.n_users), replace=False))
    p = copy.copy(proto)
    p.fit = proto.fit[proto.fit["user"].isin(keep)].reset_index(drop=True)
    p.target = proto.target[proto.target["user"].isin(keep)].reset_index(drop=True)
    p.eval_users = np.sort(p.target["user"].unique())
    p.fit_keys = np.sort(p.fit["user"].to_numpy() * p.n_items + p.fit["item"].to_numpy())
    p.target_keys = np.sort(p.target["user"].to_numpy() * p.n_items + p.target["item"].to_numpy())
    order = np.argsort(p.fit["user"].to_numpy(), kind="stable")
    p.fit_items = p.fit["item"].to_numpy()[order]
    p.fit_indptr = np.concatenate([[0], np.cumsum(np.bincount(p.fit["user"], minlength=p.n_users))])
    return p
