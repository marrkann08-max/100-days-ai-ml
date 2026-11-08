"""A small CPU renderer for face rigs (preview window, video export and tests).

The game engine is the real renderer; this one exists so the system can be
seen and tested without one. It rasterises triangle ids into an id buffer in
painter's order, then textures every covered pixel in one vectorised remap per
part. A frame takes a few milliseconds at preview size.
"""

from __future__ import annotations

import cv2
import numpy as np

from kindred.avatar.rig import FACE_HEIGHT_M, FaceRig

BACKGROUND = (236, 226, 214)
PIVOT = np.array([0.0, -0.55 * FACE_HEIGHT_M, -0.06])   # roughly the top of the neck


def rotation(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Rotation matrix from head angles in degrees (yaw left/right, pitch up/down, roll tilt)."""
    y, p, r = np.radians([yaw, pitch, roll])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return ry @ rx @ rz


def render(rig: FaceRig, weights: dict[str, float] | None = None, head=(0.0, 0.0, 0.0),
           size: tuple[int, int] = (480, 540), zoom: float = 1.0,
           background=BACKGROUND) -> np.ndarray:
    """Render the rig to an RGB image of ``size`` (width, height)."""
    width, height = size
    weights = weights or {}
    rot = rotation(*head)
    scale = zoom * height / (FACE_HEIGHT_M * 2.3)

    dst, depth, part_of, src = [], [], [], []
    for k, part in enumerate(rig.parts):
        verts = (part.posed(weights) - PIVOT) @ rot.T + PIVOT
        screen = np.c_[width / 2 + verts[:, 0] * scale, height * 0.46 - verts[:, 1] * scale]
        tri_screen = screen[part.triangles]
        a, b, c = tri_screen[:, 0], tri_screen[:, 1], tri_screen[:, 2]
        area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        # Counter-clockwise in world space (y up) is clockwise on screen (y down).
        keep = area < -0.25
        dst.append(tri_screen[keep])
        depth.append(verts[part.triangles[keep]][:, :, 2].mean(axis=1))
        part_of.append(np.full(int(keep.sum()), k))
        if part.texture is not None:
            th, tw = part.texture.shape[:2]
            src.append(part.uvs[part.triangles[keep]] * [tw - 1, th - 1])
        else:
            src.append(np.zeros((int(keep.sum()), 3, 2)))

    dst = np.concatenate(dst)
    depth = np.concatenate(depth)
    part_of = np.concatenate(part_of)
    src = np.concatenate(src)

    order = np.argsort(depth, kind="stable")          # far to near
    ids = np.full((height, width), -1, np.int32)
    for t in order:
        cv2.fillConvexPoly(ids, np.round(dst[t]).astype(np.int32), int(t))

    out = np.empty((height, width, 3), np.uint8)
    out[:] = background
    covered = ids >= 0
    if not covered.any():
        return out

    # Per-triangle affine map from screen to texture: [x, y, 1] @ A = [u, v].
    D = np.concatenate([dst, np.ones((len(dst), 3, 1))], axis=2)
    A = np.linalg.solve(D + np.eye(3) * 1e-9, src)    # (m, 3, 2)
    ys, xs = np.nonzero(covered)
    tri = ids[ys, xs]
    coords = np.c_[xs, ys, np.ones_like(xs)].astype(np.float64)
    uv = np.einsum("ni,nij->nj", coords, A[tri])

    pixel_part = part_of[tri]
    for k, part in enumerate(rig.parts):
        sel = pixel_part == k
        if not sel.any():
            continue
        if part.texture is None:
            out[ys[sel], xs[sel]] = part.color
            continue
        # remap wants a 2-D map smaller than 32767 on each side: lay the pixels out in rows.
        n = int(sel.sum())
        rows = -(-n // 1024)
        maps = np.zeros((2, rows * 1024), np.float32)
        maps[0, :n], maps[1, :n] = uv[sel, 0], uv[sel, 1]
        sampled = cv2.remap(part.texture, maps[0].reshape(rows, 1024), maps[1].reshape(rows, 1024),
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out[ys[sel], xs[sel]] = sampled.reshape(-1, 3)[:n]
    return out
