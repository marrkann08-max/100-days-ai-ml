"""Catching it: steganalysis.

1. Chi-square attack (Westfeld & Pfitzmann, 1999). Replacing last bits makes
   each pair of values (2k, 2k+1) equally common, because a random bit puts a
   pixel in either half of its pair. Natural images don't do that. The test
   measures how even the pairs are. It's excellent against `replace`, and
   useless against `match`, which doesn't even out the pairs.

2. A learned detector. Hiding adds tiny noise. Subtract each pixel's
   prediction from its neighbours (a high-pass "residual"), and the noise
   shows up in the residual's statistics. A logistic regression, written
   from scratch, learns which statistics give it away, from examples of
   clean and stego images.
"""
import numpy as np
from scipy.stats import chi2


def chi_square_p(img):
    """Probability that the image's value pairs look this even by chance (near 1 = suspicious)."""
    h = np.bincount(img.reshape(-1), minlength=256).astype(float)
    even, odd = h[0::2], h[1::2]
    expected = (even + odd) / 2
    keep = expected > 5
    stat = (((even - expected) ** 2) / np.maximum(expected, 1e-9))[keep].sum()
    return float(1 - chi2.cdf(stat, max(keep.sum() - 1, 1)))


def residual_features(img):
    """Statistics of the high-pass residual, which is where hidden noise lives."""
    x = img.astype(float)
    feats = []
    for c in range(x.shape[2]):
        ch = x[..., c]
        pred = (np.roll(ch, 1, 0) + np.roll(ch, -1, 0) + np.roll(ch, 1, 1) + np.roll(ch, -1, 1)) / 4
        r = (ch - pred)[1:-1, 1:-1]
        a = np.abs(r)
        hist = np.histogram(np.clip(r, -3, 3), bins=12, range=(-3, 3))[0] / r.size
        feats += [a.mean(), (r ** 2).mean(), (a < 0.25).mean(), (a < 0.5).mean(), (a < 1).mean(),
                  np.mean(np.abs(np.diff(ch, axis=1)) == 0), np.mean(np.abs(np.diff(ch, axis=0)) == 0)]
        feats += list(hist)
        lsb = (img[..., c] & 1).astype(float)
        feats.append(np.mean(lsb[:, 1:] == lsb[:, :-1]))       # neighbouring last bits agree?
        h = np.bincount(img[..., c].reshape(-1), minlength=256).astype(float)
        e = (h[0::2] + h[1::2]) / 2
        k = e > 5
        feats.append(np.log1p((((h[0::2] - e) ** 2) / np.maximum(e, 1e-9))[k].sum() / max(k.sum(), 1)))  # pair evenness
    return np.array(feats)


def auc(scores_clean, scores_stego):
    """Chance that a random stego image scores higher than a random clean one (0.5 = guessing)."""
    a, b = np.asarray(scores_clean), np.asarray(scores_stego)
    return float((b[:, None] > a[None, :]).mean() + 0.5 * (b[:, None] == a[None, :]).mean())


class Logistic:
    """Logistic regression trained with gradient descent, on standardised features."""

    def fit(self, x, y, steps=3000, lr=0.3, l2=1e-3):
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-9
        z = (x - self.mu) / self.sd
        self.w = np.zeros(z.shape[1])
        self.b = 0.0
        for _ in range(steps):
            p = 1 / (1 + np.exp(-(z @ self.w + self.b)))
            g = p - y
            self.w -= lr * (z.T @ g / len(y) + l2 * self.w)
            self.b -= lr * g.mean()
        return self

    def prob(self, x):
        z = (np.atleast_2d(x) - self.mu) / self.sd
        return 1 / (1 + np.exp(-(z @ self.w + self.b)))
