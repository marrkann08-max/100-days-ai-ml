"""Texture fingerprints from a random, untrained convolutional network.

Gatys et al. showed that the correlations between CNN feature maps (Gram
matrices) describe a texture while ignoring where things are. Ustyuzhaninov
et al. then showed that even random, untrained filters do this surprisingly
well. That's what this module does, in plain NumPy with FFT convolutions:

    image -> 5x5 conv (24 filters) -> ReLU -> 2x2 avg pool
          -> 5x5 conv (32 filters) -> ReLU
    fingerprint = Gram matrix of each layer + radially averaged power spectrum

Two textures are similar when their fingerprints are close.
"""
import numpy as np

_RNG = np.random.default_rng(2026)          # fixed: the network never changes
_W1 = _RNG.standard_normal((24, 1, 5, 5))
_W2 = _RNG.standard_normal((32, 24, 5, 5))
_W1 /= np.sqrt((_W1 ** 2).sum(axis=(1, 2, 3), keepdims=True))
_W2 /= np.sqrt((_W2 ** 2).sum(axis=(1, 2, 3), keepdims=True))
_B1 = 0.05 * _RNG.standard_normal(24)
_B2 = 0.05 * _RNG.standard_normal(32)


def normalise(img):
    """Zero mean, unit spread. A flat image stays flat (all zeros)."""
    img = np.asarray(img, float)
    sd = img.std()
    return (img - img.mean()) / sd if sd > 1e-6 else np.zeros_like(img)


def _conv(x, w):
    """Circular 'same' convolution. x: (C_in, H, W), w: (C_out, C_in, k, k)."""
    _, h, wd = x.shape
    k = w.shape[-1]
    pad = np.zeros(w.shape[:2] + (h, wd))
    pad[..., :k, :k] = w
    pad = np.roll(pad, (-(k // 2), -(k // 2)), axis=(2, 3))
    out = np.fft.irfft2(np.einsum("oihw,ihw->ohw", np.fft.rfft2(pad), np.fft.rfft2(x)), s=(h, wd))
    return out


def _pool(x):
    c, h, w = x.shape
    return x[:, :h // 2 * 2, :w // 2 * 2].reshape(c, h // 2, 2, w // 2, 2).mean(axis=(2, 4))


def _gram(f):
    flat = f.reshape(f.shape[0], -1)
    return flat @ flat.T / flat.shape[1]


def spectrum(img, bins=24):
    """Log power at each spatial frequency band: tells spot size and stripe spacing."""
    p = np.abs(np.fft.fftshift(np.fft.fft2(img))) ** 2
    h, w = img.shape
    yy, xx = np.indices((h, w))
    r = np.hypot(yy - h / 2, xx - w / 2) / (min(h, w) / 2)
    idx = np.clip((r * bins).astype(int), 0, bins)
    total = np.bincount(idx.ravel(), p.ravel(), bins + 1)[1:bins]
    count = np.bincount(idx.ravel(), minlength=bins + 1)[1:bins]
    band = total / np.maximum(count, 1)
    return np.log1p(band / (band.sum() + 1e-9) * 1e3)


def fingerprint(img):
    x = normalise(img)[None]
    a1 = np.maximum(_conv(x, _W1) + _B1[:, None, None], 0)
    a2 = np.maximum(_conv(_pool(a1), _W2) + _B2[:, None, None], 0)
    return {"g1": _gram(a1), "g2": _gram(a2), "spec": spectrum(normalise(img))}


def distance(fa, fb):
    """Relative difference between two fingerprints (0 = identical texture)."""
    d = 0.0
    for key in ("g1", "g2"):
        d += np.sum((fa[key] - fb[key]) ** 2) / (np.sum(fb[key] ** 2) + 1e-9)
    d += np.mean((fa["spec"] - fb["spec"]) ** 2)
    return float(d)
