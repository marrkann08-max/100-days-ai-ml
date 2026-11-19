"""k-means colour palettes, from scratch, in a perceptual colour space.

RGB distances don't match what eyes see: two greens can be far apart in RGB
and look the same, while a small RGB step in the blues is very visible.
CIELAB is built so that equal distances look roughly equally different, so
clustering pixels in Lab gives palettes that look more like the picture.
"""
import numpy as np

# --- colour spaces (sRGB D65 <-> CIELAB) ---------------------------------

_M = np.array([[0.4124564, 0.3575761, 0.1804375],
               [0.2126729, 0.7151522, 0.0721750],
               [0.0193339, 0.1191920, 0.9503041]])
_WHITE = np.array([0.95047, 1.0, 1.08883])


def rgb_to_lab(rgb):
    """rgb: (..., 3) floats in [0, 1] -> Lab (L in 0..100)."""
    c = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = c @ _M.T / _WHITE
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def lab_to_rgb(lab):
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], -1)
    xyz = np.where(f ** 3 > 216 / 24389, f ** 3, (116 * f - 16) / (24389 / 27)) * _WHITE
    c = xyz @ np.linalg.inv(_M).T
    rgb = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055)
    return np.clip(rgb, 0, 1)


# --- k-means -----------------------------------------------------------------

def kmeans_pp_init(x, k, rng):
    """k-means++: each new centre is picked far from the ones already chosen."""
    centres = [x[rng.integers(len(x))]]
    d2 = ((x - centres[0]) ** 2).sum(1)
    for _ in range(1, k):
        centres.append(x[rng.choice(len(x), p=d2 / d2.sum())])
        d2 = np.minimum(d2, ((x - centres[-1]) ** 2).sum(1))
    return np.array(centres)


def kmeans(x, k, iters=30, seed=0, init="++"):
    """Returns (centres, labels, inertia). x: (n, d)."""
    rng = np.random.default_rng(seed)
    centres = kmeans_pp_init(x, k, rng) if init == "++" else x[rng.choice(len(x), k, replace=False)].copy()
    for _ in range(iters):
        d = ((x[:, None, :] - centres[None]) ** 2).sum(-1)
        labels = d.argmin(1)
        new = np.array([x[labels == j].mean(0) if np.any(labels == j) else centres[j] for j in range(k)])
        if np.allclose(new, centres, atol=1e-4):
            centres = new
            break
        centres = new
    d = ((x[:, None, :] - centres[None]) ** 2).sum(-1)
    labels = d.argmin(1)
    return centres, labels, float(d.min(1).sum())


# --- palettes ----------------------------------------------------------------

def sample_pixels(img, n=6000, seed=0):
    px = img.reshape(-1, 3)
    rng = np.random.default_rng(seed)
    return px[rng.choice(len(px), min(n, len(px)), replace=False)]


def palette(img, k=6, space="lab", seed=0):
    """Dominant colours of an RGB float image, as (colours rgb (k, 3), share of pixels (k,)), sorted by share."""
    px = sample_pixels(img, seed=seed)
    x = rgb_to_lab(px) if space == "lab" else px
    centres, labels, _ = kmeans(x, k, seed=seed)
    share = np.bincount(labels, minlength=k) / len(labels)
    colours = lab_to_rgb(centres) if space == "lab" else centres
    order = np.argsort(-share)
    return colours[order], share[order]


def posterise(img, colours):
    """Repaint every pixel with its nearest palette colour (measured in Lab)."""
    lab = rgb_to_lab(img.reshape(-1, 3))
    pal = rgb_to_lab(colours)
    idx = ((lab[:, None, :] - pal[None]) ** 2).sum(-1).argmin(1)
    return colours[idx].reshape(img.shape)


def transfer(target, source_colours, k=None):
    """Repaint `target` with another picture's palette.

    Cluster the target into the same number of colours, then pair its clusters
    with the source colours by lightness (darkest with darkest, and so on),
    and shift every pixel by its cluster's offset in Lab, so texture and
    shading survive.
    """
    k = k or len(source_colours)
    lab = rgb_to_lab(target.reshape(-1, 3))
    px = sample_pixels(target)
    centres, _, _ = kmeans(rgb_to_lab(px), k)
    src = rgb_to_lab(source_colours)
    pairs = dict(zip(np.argsort(centres[:, 0]), np.argsort(src[:, 0])))
    labels = ((lab[:, None, :] - centres[None]) ** 2).sum(-1).argmin(1)
    shift = np.array([src[pairs[j]] - centres[j] for j in range(k)])
    # soft blend between the two nearest clusters avoids hard edges
    d = ((lab[:, None, :] - centres[None]) ** 2).sum(-1)
    w = np.exp(-(d - d.min(1, keepdims=True)) / 60.0)
    w /= w.sum(1, keepdims=True)
    out = lab + w @ shift
    return lab_to_rgb(out).reshape(target.shape)


def delta_e(a, b):
    """Mean perceptual difference between two RGB images (CIE76 ΔE)."""
    return float(np.linalg.norm(rgb_to_lab(a) - rgb_to_lab(b), axis=-1).mean())
