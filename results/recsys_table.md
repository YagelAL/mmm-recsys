### FINAL: fit trainval, evaluate test_final (n = 8933 users; mean [95% percentile bootstrap CI, 1000 resamples])

| Model | Recall@10 | NDCG@10 | HitRate@10 | Coverage@10 |
|---|---|---|---|---|
| MostPopular | 0.0132 [0.0112, 0.0152] | 0.0073 [0.0063, 0.0085] | 0.0245 [0.0215, 0.0277] | 0.0006 (point) |
| RecentlyPopular(W=90d) | 0.0141 [0.0122, 0.0163] | 0.0085 [0.0073, 0.0097] | 0.0284 [0.0252, 0.0322] | 0.0006 (point) |
| BPR-MF | 0.0217 [0.0192, 0.0242] | 0.0136 [0.0120, 0.0153] | 0.0413 [0.0376, 0.0454] | 0.0126 (point) |
| BPR-MF, mean over seeds 0,1,2 [min, max] (n_seeds=3) | 0.0210 [0.0205, 0.0217] | 0.0131 [0.0126, 0.0136] | 0.0403 [0.0390, 0.0413] | 0.0128 [0.0123, 0.0135] |

### Tuning window: fit train, evaluate val (selection-biased for BPR and W) (n = 10586 users; mean [95% percentile bootstrap CI, 1000 resamples])

| Model | Recall@10 | NDCG@10 | HitRate@10 | Coverage@10 |
|---|---|---|---|---|
| MostPopular | 0.0168 [0.0145, 0.0189] | 0.0085 [0.0074, 0.0096] | 0.0299 [0.0268, 0.0333] | 0.0007 (point) |
| RecentlyPopular(W=90d) | 0.0234 [0.0210, 0.0259] | 0.0144 [0.0129, 0.0159] | 0.0402 [0.0367, 0.0440] | 0.0008 (point) |
| BPR-MF | 0.0250 [0.0223, 0.0277] | 0.0149 [0.0132, 0.0166] | 0.0408 [0.0370, 0.0446] | 0.0122 (point) |

### Secondary: fit train, evaluate test (n = 5933 users; mean [95% percentile bootstrap CI, 1000 resamples])

| Model | Recall@10 | NDCG@10 | HitRate@10 | Coverage@10 |
|---|---|---|---|---|
| MostPopular | 0.0193 [0.0162, 0.0224] | 0.0096 [0.0080, 0.0112] | 0.0302 [0.0258, 0.0347] | 0.0006 (point) |
| RecentlyPopular(W=90d) | 0.0226 [0.0193, 0.0262] | 0.0121 [0.0104, 0.0140] | 0.0346 [0.0302, 0.0393] | 0.0007 (point) |
| BPR-MF | 0.0222 [0.0189, 0.0256] | 0.0130 [0.0110, 0.0152] | 0.0335 [0.0288, 0.0383] | 0.0113 (point) |

Coverage@10 is a point value (catalog-level, depends on n users); its uncertainty note is the seed spread above.

### Paired differences, BPR-MF (seed 0) minus baseline (mean per-user difference [95% percentile CI, 2000 paired bootstrap resamples]; wins/losses)

| Window | n | Baseline | dNDCG@10 | dRecall@10 | dHitRate@10 | wins/losses (NDCG) |
|---|---|---|---|---|---|---|
| final_trainval_to_test_final | 8933 | MostPopular | +0.0063 [+0.0048, +0.0078] | +0.0084 [+0.0062, +0.0107] | +0.0168 [+0.0132, +0.0204] | 308/116 |
| final_trainval_to_test_final | 8933 | RecentlyPopular(W=90d) | +0.0052 [+0.0037, +0.0066] | +0.0075 [+0.0050, +0.0101] | +0.0129 [+0.0090, +0.0168] | 294/170 |
| validation_train_to_val | 10586 | MostPopular | +0.0064 [+0.0051, +0.0078] | +0.0082 [+0.0061, +0.0104] | +0.0109 [+0.0077, +0.0142] | 349/123 |
| validation_train_to_val | 10586 | RecentlyPopular(W=90d) | +0.0006 [-0.0012, +0.0025] | +0.0016 [-0.0008, +0.0044] | +0.0006 [-0.0030, +0.0044] | 327/266 |
| secondary_train_to_test | 5933 | MostPopular | +0.0035 [+0.0016, +0.0054] | +0.0028 [-0.0003, +0.0059] | +0.0034 [-0.0008, +0.0074] | 163/86 |
| secondary_train_to_test | 5933 | RecentlyPopular(W=90d) | +0.0010 [-0.0011, +0.0030] | -0.0004 [-0.0039, +0.0030] | -0.0010 [-0.0057, +0.0034] | 148/125 |
| final, BPR seed 1 | 8933 | MostPopular | +0.0056 [+0.0042, +0.0071] | +0.0078 [+0.0056, +0.0101] | +0.0160 [+0.0123, +0.0197] | 319/102 |
| final, BPR seed 1 | 8933 | RecentlyPopular(W=90d) | +0.0045 [+0.0031, +0.0059] | +0.0069 [+0.0044, +0.0094] | +0.0121 [+0.0079, +0.0161] | 276/160 |
| final, BPR seed 2 | 8933 | MostPopular | +0.0053 [+0.0038, +0.0067] | +0.0073 [+0.0049, +0.0095] | +0.0144 [+0.0107, +0.0179] | 299/114 |
| final, BPR seed 2 | 8933 | RecentlyPopular(W=90d) | +0.0042 [+0.0027, +0.0056] | +0.0063 [+0.0037, +0.0088] | +0.0105 [+0.0065, +0.0144] | 276/167 |
| final, post-hoc | 8933 | RecentlyPopular(W=180d), best W in hindsight | +0.0027 [+0.0012, +0.0041] | +0.0041 [+0.0017, +0.0064] | +0.0075 [+0.0038, +0.0113] | 270/185 |

The last row is a post-hoc sensitivity check on the test window, not a selection (W=90 was chosen on val).

### RecentlyPopular W sensitivity (point values, NDCG@10 / Recall@10 / HitRate@10; W=90 chosen on val)

| Window | W (days) | NDCG@10 | Recall@10 | HitRate@10 |
|---|---|---|---|---|
| final_trainval_to_test_final | 30 | 0.0053 | 0.0095 | 0.0224 |
| final_trainval_to_test_final | 90 | 0.0085 | 0.0141 | 0.0284 |
| final_trainval_to_test_final | 180 | 0.0109 | 0.0176 | 0.0338 |
| final_trainval_to_test_final | 365 | 0.0092 | 0.0170 | 0.0308 |
| validation_train_to_val | 30 | 0.0135 | 0.0219 | 0.0378 |
| validation_train_to_val | 90 | 0.0144 | 0.0234 | 0.0402 |
| validation_train_to_val | 180 | 0.0143 | 0.0231 | 0.0401 |
| validation_train_to_val | 365 | 0.0143 | 0.0236 | 0.0409 |
| secondary_train_to_test | 30 | 0.0132 | 0.0200 | 0.0312 |
| secondary_train_to_test | 90 | 0.0121 | 0.0226 | 0.0346 |
| secondary_train_to_test | 180 | 0.0117 | 0.0220 | 0.0339 |
| secondary_train_to_test | 365 | 0.0135 | 0.0221 | 0.0342 |

### Tuning limitations

- best lr 0.001136 is at the lower edge of the search range [1e-3, 5e-2]
- per-trial 75 s wall cap truncated 5 trials [14, 17, 18, 21, 22]; tuning depends on CPU speed
- search space and config kept (selected on val before test was seen); not widened post hoc
