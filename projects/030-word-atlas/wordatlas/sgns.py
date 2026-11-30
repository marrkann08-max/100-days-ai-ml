"""word2vec: skip-gram with negative sampling (Mikolov et al., 2013), in PyTorch.

Every word gets two vectors: one for when it is the centre word (`inp`) and
one for when it is a context word (`out`). For each real (centre, context) pair
the model is pushed to make their dot product large, and for k random "noise"
words, drawn in proportion to frequency^0.75, to make it small:

    loss = -log sigmoid(v_c . u_o) - sum_k log sigmoid(-v_c . u_k)

Words that appear in similar contexts end up with similar centre vectors; those
are the word vectors kept at the end.
"""
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .corpus import window_pairs


class SkipGram(nn.Module):
    def __init__(self, vocab_size, dim=100):
        super().__init__()
        self.inp = nn.Embedding(vocab_size, dim, sparse=True)
        self.out = nn.Embedding(vocab_size, dim, sparse=True)
        nn.init.uniform_(self.inp.weight, -0.5 / dim, 0.5 / dim)
        nn.init.zeros_(self.out.weight)                     # as in the original C code

    def forward(self, centre, context, noise):
        v = self.inp(centre)                                # (B, d)
        pos = (v * self.out(context)).sum(1)                # (B,)
        neg = torch.bmm(self.out(noise), v.unsqueeze(2)).squeeze(2)   # (B, k)
        return -(F.logsigmoid(pos) + F.logsigmoid(-neg).sum(1)).mean()


def noise_table(counts, size=10_000_000, power=0.75, seed=0):
    """A long array of word ids where each word appears in proportion to count^0.75."""
    p = counts.astype(np.float64) ** power
    p /= p.sum()
    return torch.from_numpy(np.random.default_rng(seed).choice(len(counts), size, p=p).astype(np.int64))


def train(vocab, ids, dim=100, window=5, negatives=5, epochs=3, batch=4096, lr=0.003, chunk=2_000_000,
          subsample=1e-4, seed=0, log=print):
    """Train on an id array; returns the centre-word vectors as a float32 numpy array."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SkipGram(len(vocab), dim)
    opt = torch.optim.SparseAdam(model.parameters(), lr=lr)
    table = noise_table(vocab.counts, seed=seed)
    step, t0 = 0, time.time()
    for epoch in range(epochs):
        kept = vocab.subsample(ids, rng, subsample)
        for start in range(0, len(kept), chunk):
            c, x = window_pairs(kept[start:start + chunk + window], window, rng)
            order = rng.permutation(len(c))
            c = torch.from_numpy(c[order].astype(np.int64))
            x = torch.from_numpy(x[order].astype(np.int64))
            for i in range(0, len(c), batch):
                cb, xb = c[i:i + batch], x[i:i + batch]
                noise = table[torch.randint(len(table), (len(cb), negatives))]
                loss = model(cb, xb, noise)
                opt.zero_grad()
                loss.backward()
                opt.step()
                step += 1
                if log and step % 2000 == 0:
                    log(f"epoch {epoch + 1}  tokens {start:>10,}  loss {loss.item():.3f}  {time.time() - t0:5.0f}s")
    return model.inp.weight.detach().numpy().copy()
