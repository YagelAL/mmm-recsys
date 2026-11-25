Final window, k=10, n_users=8933, n_seeds=10 (baselines: 1 run). Seed spread = mean, SD (ddof 1), min-max over per-seed means.

| Model | NDCG@10 mean | SD | min | max | Recall@10 mean | HitRate@10 mean |
|---|---|---|---|---|---|---|
| SASRec | 0.01612 | 0.00101 | 0.01427 | 0.01781 | 0.02692 | 0.05096 |
| BPR-MF | 0.01281 | 0.00040 | 0.01232 | 0.01362 | 0.02057 | 0.03951 |
| MostPopular | 0.00733 | - | 0.00733 | 0.00733 | 0.01322 | 0.02452 |
| RecentlyPopular(W=90d) | 0.00847 | - | 0.00847 | 0.00847 | 0.01414 | 0.02843 |

Primary (seeds 0-9): NDCG@10 difference, two-level percentile bootstrap (users and seeds), B=2000, seed 12345.

| Comparison | n_users | n_seeds (SASRec/other) | diff | 95% CI | excludes 0 |
|---|---|---|---|---|---|
| SASRec_vs_BPR-MF | 8933 | 10/10 | +0.00330 | [+0.00192, +0.00468] | True |
| SASRec_vs_RecentlyPopular(W=90d) | 8933 | 10/1 | +0.00765 | [+0.00609, +0.00911] | True |

Sensitivity (SASRec and BPR seeds 1-9): NDCG@10 difference, two-level percentile bootstrap (users and seeds), B=2000, seed 12345.

| Comparison | n_users | n_seeds (SASRec/other) | diff | 95% CI | excludes 0 |
|---|---|---|---|---|---|
| SASRec_vs_BPR-MF | 8933 | 9/9 | +0.00350 | [+0.00212, +0.00498] | True |
| SASRec_vs_RecentlyPopular(W=90d) | 8933 | 9/1 | +0.00776 | [+0.00616, +0.00927] | True |
