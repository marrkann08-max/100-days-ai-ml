"""Geometric blendshapes for a 468-point face mesh.

A blendshape (morph target) is a per-vertex offset that a game engine adds to
the neutral mesh, scaled by a weight in [0, 1]. Here every offset is computed
from the neutral geometry alone, so any face, whether the built-in canonical
face or one reconstructed from a photo, gets the same set of expressions.

Two techniques are used:

- The jaw is a rigid rotation about a hinge near the ears, masked so it moves
  the lower face only.
- Everything else uses scattered-data interpolation: a few landmarks ("handles")
  get an explicit offset, others are pinned at zero, and the offset spreads to
  nearby vertices with a Gaussian falloff.
"""

from __future__ import annotations

import numpy as np

from kindred.avatar import topology as T


def spread(vertices: np.ndarray, handles: list[int], offsets: np.ndarray, sigma: float) -> np.ndarray:
    """Interpolate handle offsets to every vertex.

    Each vertex takes a Gaussian-weighted average of the handle offsets (pinned
    handles contribute zeros), faded out by its distance to the nearest handle.
    """
    handles = np.asarray(handles)
    offsets = np.asarray(offsets, dtype=np.float64)
    d = np.linalg.norm(vertices[:, None, :] - vertices[handles][None, :, :], axis=2)
    g = np.exp(-(d / sigma) ** 2)
    avg = (g @ offsets) / np.maximum(g.sum(axis=1, keepdims=True), 1e-12)
    fade = np.exp(-(d.min(axis=1) / sigma) ** 2)
    out = avg * fade[:, None]
    out[handles] = offsets
    return out


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


class FaceMetrics:
    """Reference lengths and points measured on the neutral face."""

    def __init__(self, v: np.ndarray):
        self.v = v
        self.height = float(np.linalg.norm(v[T.FOREHEAD_TOP] - v[T.CHIN]))
        inner = list(T.INNER_UPPER_LIP) + list(T.INNER_LOWER_LIP)
        self.mouth = v[inner].mean(axis=0)
        self.mouth_half_width = float(np.linalg.norm(v[T.MOUTH_LEFT_CORNER] - v[T.MOUTH_RIGHT_CORNER]) / 2)


def jaw_open(v: np.ndarray, m: FaceMetrics, drop: float = 0.10) -> np.ndarray:
    H = m.height
    hinge_y = (v[T.RIGHT_CHEEK_EDGE, 1] + v[T.LEFT_CHEEK_EDGE, 1]) / 2
    hinge_z = min(v[T.RIGHT_CHEEK_EDGE, 2], v[T.LEFT_CHEEK_EDGE, 2]) - 0.25 * H
    # Pick the angle that lowers the centre of the lower lip by `drop` x face height.
    lip = v[14]
    lever = np.hypot(lip[1] - hinge_y, lip[2] - hinge_z)
    angle = np.arcsin(min(0.9, drop * H / lever))
    dy, dz = v[:, 1] - hinge_y, v[:, 2] - hinge_z
    cos, sin = np.cos(angle), np.sin(angle)
    rotated_y = dy * cos - dz * sin
    rotated_z = dy * sin + dz * cos
    full = np.zeros_like(v)
    full[:, 1] = rotated_y - dy
    full[:, 2] = rotated_z - dz

    weight = _smoothstep(m.mouth[1] + 0.005 * H, m.mouth[1] - 0.04 * H, v[:, 1])
    upper = set(T.OUTER_UPPER_LIP) | set(T.INNER_UPPER_LIP)
    lower = set(T.OUTER_LOWER_LIP) | set(T.INNER_LOWER_LIP)
    corners = {T.MOUTH_RIGHT_CORNER, T.MOUTH_LEFT_CORNER, 78, 308}
    for i in upper:
        weight[i] = 0.0
    for i in lower:
        weight[i] = 1.0
    for i in corners:
        weight[i] = 0.35
    return full * weight[:, None]


def _corner(v: np.ndarray, m: FaceMetrics, side: str, up: float, out: float, forward: float) -> np.ndarray:
    H = m.height
    corners = {"Left": (T.MOUTH_LEFT_CORNER, 308), "Right": (T.MOUTH_RIGHT_CORNER, 78)}
    moving = list(corners[side])
    other = list(corners["Right" if side == "Left" else "Left"])
    direction = np.sign(v[moving[0], 0] - m.mouth[0])
    offset = np.array([direction * out * H, up * H, forward * H])
    pinned = other + [0, 13, 14, 17, T.NOSE_TIP, T.CHIN, 145, 374]
    offsets = np.vstack([np.tile(offset, (len(moving), 1)), np.zeros((len(pinned), 3))])
    return spread(v, moving + pinned, offsets, 0.085 * H)


def _blink(v: np.ndarray, m: FaceMetrics, upper: tuple, lower: tuple, brow: tuple) -> np.ndarray:
    H = m.height
    lids = list(upper[1:-1])
    offsets = [(v[lo] - v[up]) * 0.95 + np.array([0, 0, 0.004 * H]) for up, lo in zip(upper[1:-1], lower[1:-1])]
    pinned = [upper[0], upper[-1]] + list(lower[1:-1]) + list(brow)
    all_offsets = np.vstack([np.array(offsets), np.zeros((len(pinned), 3))])
    return spread(v, lids + pinned, all_offsets, 0.03 * H)


def _brows(v: np.ndarray, m: FaceMetrics, moving: list[int], offsets: np.ndarray, pinned: list[int]) -> np.ndarray:
    all_offsets = np.vstack([offsets, np.zeros((len(pinned), 3))])
    return spread(v, moving + pinned, all_offsets, 0.06 * m.height)


def _pucker(v: np.ndarray, m: FaceMetrics, squeeze: float, forward: float, open_: float) -> np.ndarray:
    H = m.height
    lips = sorted(set(T.OUTER_UPPER_LIP) | set(T.OUTER_LOWER_LIP) | set(T.INNER_UPPER_LIP) | set(T.INNER_LOWER_LIP))
    offsets = np.zeros((len(lips), 3))
    for k, i in enumerate(lips):
        offsets[k, 0] = -(v[i, 0] - m.mouth[0]) * squeeze
        offsets[k, 2] = forward * H
        if i in T.INNER_UPPER_LIP[1:-1]:
            offsets[k, 1] = open_ * 0.4 * H
        elif i in T.INNER_LOWER_LIP[1:-1]:
            offsets[k, 1] = -open_ * H
    pinned = [T.NOSE_TIP, T.CHIN, T.RIGHT_CHEEK_EDGE, T.LEFT_CHEEK_EDGE, 145, 374]
    all_offsets = np.vstack([offsets, np.zeros((len(pinned), 3))])
    return spread(v, lips + pinned, all_offsets, 0.07 * H)


def build(vertices: np.ndarray) -> dict[str, np.ndarray]:
    """All blendshape offsets for a neutral face, keyed by ARKit name."""
    v = np.asarray(vertices, dtype=np.float64)
    m = FaceMetrics(v)
    H = m.height
    lids_r = list(T.RIGHT_EYE_UPPER) + list(T.RIGHT_EYE_LOWER)
    lids_l = list(T.LEFT_EYE_UPPER) + list(T.LEFT_EYE_LOWER)
    inner = list(T.RIGHT_BROW_INNER) + list(T.LEFT_BROW_INNER)
    outer = [i for i in T.RIGHT_BROW + T.LEFT_BROW if i not in inner]
    up = np.vstack([np.tile([0, 0.035 * H, 0], (len(inner), 1)), np.tile([0, 0.012 * H, 0], (len(outer), 1))])

    def brow_down(brow: tuple, lids: list[int]) -> np.ndarray:
        direction = -np.sign(v[brow[0], 0] - m.mouth[0])
        offsets = np.array([[direction * 0.008 * H, -0.022 * H, 0.0]] * len(brow))
        return _brows(v, m, list(brow), offsets, lids)

    shapes = {
        "eyeBlinkLeft": _blink(v, m, T.LEFT_EYE_UPPER, T.LEFT_EYE_LOWER, T.LEFT_BROW),
        "eyeBlinkRight": _blink(v, m, T.RIGHT_EYE_UPPER, T.RIGHT_EYE_LOWER, T.RIGHT_BROW),
        "jawOpen": jaw_open(v, m),
        "mouthSmileLeft": _corner(v, m, "Left", up=0.03, out=0.03, forward=-0.008),
        "mouthSmileRight": _corner(v, m, "Right", up=0.03, out=0.03, forward=-0.008),
        "mouthFrownLeft": _corner(v, m, "Left", up=-0.03, out=0.008, forward=0.0),
        "mouthFrownRight": _corner(v, m, "Right", up=-0.03, out=0.008, forward=0.0),
        "mouthPucker": _pucker(v, m, squeeze=0.35, forward=0.03, open_=0.0),
        "mouthFunnel": _pucker(v, m, squeeze=0.22, forward=0.02, open_=0.03),
        "browInnerUp": _brows(v, m, inner + outer, up, lids_r + lids_l),
        "browDownLeft": brow_down(T.LEFT_BROW, lids_l),
        "browDownRight": brow_down(T.RIGHT_BROW, lids_r),
    }
    assert tuple(shapes) == T.BLENDSHAPES
    return {k: s.astype(np.float32) for k, s in shapes.items()}
