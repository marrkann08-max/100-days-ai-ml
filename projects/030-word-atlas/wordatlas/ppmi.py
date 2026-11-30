"""The count-based rival: positive PMI + truncated SVD (Levy, Goldberg & Dagan, 2015).

1. Count how often each pair of words appears within `window` words of each
   other, weighting distance k by (window - k + 1) / window, which is exactly
   how often word2vec's dynamic window samples that distance.
2. PMI(w, c) = log P(w, c) / (P(w) P(c)): how much more often the pair occurs
   than chance. Negative values are set to 0 (PPMI). The context distribution
   is smoothed with the same ^0.75 power word2vec uses for its noise words.
3. A rank-`dim` SVD of the PPMI matrix, U S V^T, gives word vectors U sqrt(S).

Levy & Goldberg (2014) showed that skip-gram with negative sampling implicitly
factorises a shifted PMI matrix, so this is the natural thing to compare against.
"""
import numpy as np
import torch


def cooccurrence(ids, vocab_size, window=5, chunk=2_000_000):
    """Weighted co-occurrence counts as (rows, cols, values), for words with id < vocab_size."""
    V = np.int64(vocab_size)
    acc_keys, acc_vals = np.zeros(0, np.int64), np.zeros(0, np.float64)
    for start in range(0, len(ids), chunk):
        seg = ids[start:start + chunk + window].astype(np.int64)
        keys, vals = [], []
        for k in range(1, window + 1):
            a, b = seg[:-k], seg[k:]
            ok = (a < V) & (b < V)
            w = (window - k + 1) / window
            for x, y in ((a[ok], b[ok]), (b[ok], a[ok])):      # both directions
                keys.append(x * V + y)
                vals.append(np.full(len(x), w))
        keys = np.concatenate([acc_keys] + keys)
        vals = np.concatenate([acc_vals] + vals)
        acc_keys, inv = np.unique(keys, return_inverse=True)
        acc_vals = np.bincount(inv, weights=vals)
    return acc_keys // V, acc_keys % V, acc_vals


def ppmi_vectors(ids, vocab_size=30000, window=5, dim=100, alpha=0.75, seed=0):
    rows, cols, n = cooccurrence(ids, vocab_size, window)
    word_tot = np.bincount(rows, weights=n, minlength=vocab_size)
    ctx_tot = np.bincount(cols, weights=n, minlength=vocab_size) ** alpha
    total = n.sum()
    pmi = np.log(n * ctx_tot.sum() / (word_tot[rows] * ctx_tot[cols]))
    keep = pmi > 0
    m = torch.sparse_coo_tensor(np.vstack([rows[keep], cols[keep]]), pmi[keep].astype(np.float32),
                                (vocab_size, vocab_size), check_invariants=False).coalesce()
    torch.manual_seed(seed)
    u, s, _ = torch.svd_lowrank(m, q=dim, niter=6)
    assert total > 0
    return (u * s.sqrt()).numpy(), int(keep.sum())
