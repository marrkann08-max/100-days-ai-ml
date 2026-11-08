"""Face rigs: a textured face mesh plus blendshapes, ready for a game engine.

Two ways to make one:

- ``FaceRig.canonical()`` uses MediaPipe's canonical face mesh with a painted,
  clearly non-human-likeness texture. It needs no one's photo, so it is the
  default companion face and the test fixture.
- ``FaceRig.from_photo()`` reconstructs a specific person's face from a single
  photo: MediaPipe finds 468 3D landmarks, the landmarks become the mesh, and
  the photo becomes the texture. That person must grant the ``likeness`` scope.

A rig has three parts that every renderer (the OpenCV preview, the glTF export
and the Godot client) treats the same way:

1. the face surface (468 vertices, textured);
2. a mouth interior (teeth band and dark cavity) behind the lips, which only
   shows through when the jaw opens;
3. a backdrop card behind the face with hair, neck and shoulders, so the face
   is not a floating mask.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from kindred.avatar import blendshapes as bs
from kindred.avatar import topology as T
from kindred.config import ASSETS

FACE_HEIGHT_M = 0.20        # forehead-to-chin distance after normalisation
TEETH = (236, 232, 222)
CAVITY = (70, 28, 32)

MOUTH_INTERIOR = set(T.INNER_UPPER_LIP) | set(T.INNER_LOWER_LIP)


@dataclass
class Part:
    """One drawable piece: geometry, per-vertex blendshape offsets, a material."""

    name: str
    vertices: np.ndarray                 # (n, 3) float32, metres
    triangles: np.ndarray                # (m, 3) int32, counter-clockwise from the front
    deltas: dict[str, np.ndarray]        # blendshape -> (n, 3)
    uvs: np.ndarray | None = None        # (n, 2), origin top-left
    texture: np.ndarray | None = None    # (h, w, 3) RGB uint8
    color: tuple[int, int, int] = (255, 255, 255)

    def posed(self, weights: dict[str, float]) -> np.ndarray:
        out = self.vertices.astype(np.float64).copy()
        for name, w in weights.items():
            if w and name in self.deltas:
                out += float(w) * self.deltas[name]
        return out


@dataclass
class FaceRig:
    name: str
    source: str                          # canonical | photo
    parts: list[Part] = field(default_factory=list)

    @property
    def face(self) -> Part:
        return self.parts[0]

    @property
    def blendshape_names(self) -> list[str]:
        return list(T.BLENDSHAPES)

    # ------------------------------------------------------------------ builders
    @classmethod
    def canonical(cls, obj_path: Path | None = None, texture_size: int = 512) -> "FaceRig":
        vertices, uvs, triangles = load_obj(obj_path or ASSETS / "canonical_face_model.obj")
        vertices = normalise(vertices)
        texture = paint_face(uvs, texture_size)
        backdrop = paint_backdrop(vertices)
        return cls._assemble("companion", "canonical", vertices, uvs, triangles, texture, backdrop)

    @classmethod
    def from_photo(cls, image_bgr: np.ndarray, landmarks: np.ndarray, name: str = "photo") -> "FaceRig":
        """Build a rig from a photo and its normalised MediaPipe landmarks (468+, 3)."""
        h, w = image_bgr.shape[:2]
        pts = np.asarray(landmarks, dtype=np.float64)[:468]
        px = pts[:, 0] * w
        py = pts[:, 1] * h
        # Crop generously so the backdrop card has hair, ears and neck.
        x0, x1 = px.min(), px.max()
        y0, y1 = py.min(), py.max()
        fw, fh = x1 - x0, y1 - y0
        cx0, cx1 = int(max(0, x0 - 0.45 * fw)), int(min(w, x1 + 0.45 * fw))
        cy0, cy1 = int(max(0, y0 - 0.45 * fh)), int(min(h, y1 + 0.55 * fh))
        crop = cv2.cvtColor(image_bgr[cy0:cy1, cx0:cx1], cv2.COLOR_BGR2RGB)
        scale = min(1.0, 1024 / max(crop.shape[:2]))
        if scale < 1:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cw, ch = cx1 - cx0, cy1 - cy0
        uvs = np.c_[(px - cx0) / cw, (py - cy0) / ch]
        # MediaPipe z is in roughly the same units as x (image width), negative toward the camera.
        vertices = np.c_[px, -py, -pts[:, 2] * w]
        _, _, triangles = load_obj(ASSETS / "canonical_face_model.obj")
        centre_px = np.array([px.mean(), -py.mean()])
        raw_height = np.linalg.norm(vertices[T.FOREHEAD_TOP] - vertices[T.CHIN])
        k = FACE_HEIGHT_M / raw_height
        vertices = normalise(vertices)
        corners_px = np.array([[cx0, -cy0], [cx1, -cy0], [cx1, -cy1], [cx0, -cy1]], dtype=np.float64)
        backdrop_xy = (corners_px - centre_px) * k
        return cls._assemble(name, "photo", vertices, uvs, triangles, crop, (crop, backdrop_xy))

    @classmethod
    def _assemble(cls, name, source, vertices, uvs, triangles, texture, backdrop) -> "FaceRig":
        triangles = np.array([t for t in triangles if not set(t) <= MOUTH_INTERIOR], dtype=np.int32)
        deltas = bs.build(vertices)
        face = Part("face", vertices.astype(np.float32), triangles, deltas, uvs.astype(np.float32), texture)
        teeth, cavity = mouth_parts(vertices, deltas)
        back_image, back_xy = backdrop
        card = backdrop_part(vertices, back_image, back_xy)
        return cls(name, source, [face, teeth, cavity, card])


# ---------------------------------------------------------------------- geometry
def load_obj(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertices, per-vertex UVs (origin top-left) and triangles from a Wavefront OBJ."""
    v, vt, faces = [], [], []
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            v.append([float(x) for x in p[1:4]])
        elif p[0] == "vt":
            vt.append([float(x) for x in p[1:3]])
        elif p[0] == "f":
            faces.append([tuple(int(i) - 1 for i in q.split("/")[:2]) for q in p[1:4]])
    vertices = np.array(v)
    uv_of = {}
    for face in faces:
        for vi, ti in face:
            uv_of[vi] = vt[ti]
    uvs = np.array([uv_of[i] for i in range(len(vertices))])
    uvs[:, 1] = 1.0 - uvs[:, 1]
    triangles = np.array([[vi for vi, _ in f] for f in faces], dtype=np.int32)
    return vertices, uvs, triangles


def normalise(vertices: np.ndarray) -> np.ndarray:
    """Centre the face and scale it to a real head size, in metres."""
    v = np.asarray(vertices, dtype=np.float64)
    height = np.linalg.norm(v[T.FOREHEAD_TOP] - v[T.CHIN])
    v = (v - v.mean(axis=0)) * (FACE_HEIGHT_M / height)
    return v


def mouth_parts(vertices: np.ndarray, deltas: dict[str, np.ndarray]) -> tuple[Part, Part]:
    """Teeth band hanging from the upper lip, and a dark cavity down to the lower lip.

    Both sit slightly behind the lips, so the face surface hides them while the
    mouth is closed. Their blendshape offsets copy the lip vertices they follow.
    """
    H = FACE_HEIGHT_M
    upper = list(T.INNER_UPPER_LIP)
    lower = list(T.INNER_LOWER_LIP)
    back = np.array([0, 0, -0.012 * H])
    teeth_drop = np.array([0, -0.035 * H, -0.004 * H])
    n = len(upper)

    def strip(top_idx, top_shift, bottom_idx, bottom_shift, name, color):
        top = vertices[top_idx] + top_shift
        bottom = vertices[bottom_idx] + bottom_shift
        verts = np.vstack([top, bottom])
        tris = []
        for i in range(n - 1):
            a, b, c, d = i, i + 1, n + i, n + i + 1
            tris += [[a, c, b], [b, c, d]]
        part_deltas = {k: np.vstack([dv[top_idx], dv[bottom_idx]]).astype(np.float32) for k, dv in deltas.items()}
        return Part(name, verts.astype(np.float32), np.array(tris, dtype=np.int32), part_deltas, color=color)

    teeth = strip(upper, back, upper, back + teeth_drop, "teeth", TEETH)
    cavity = strip(upper, back * 1.6 + teeth_drop, lower, back * 1.6, "mouth", CAVITY)
    return teeth, cavity


def backdrop_part(vertices: np.ndarray, image: np.ndarray, xy: np.ndarray) -> Part:
    """A flat card behind the face carrying hair, ears, neck and shoulders."""
    z = float(vertices[list(T.FACE_OVAL), 2].min()) - 0.01
    verts = np.c_[xy, np.full(4, z)].astype(np.float32)
    uvs = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    tris = np.array([[0, 3, 1], [1, 3, 2]], dtype=np.int32)
    zero = {k: np.zeros((4, 3), np.float32) for k in T.BLENDSHAPES}
    return Part("backdrop", verts, tris, zero, uvs, image)


# ---------------------------------------------------------------------- painting
SKIN = np.array([226, 190, 165])
SKIN_SHADE = np.array([200, 158, 135])
LIPS = (178, 102, 98)
BROW = (92, 70, 58)
IRIS = (88, 110, 92)
HAIR = (178, 178, 184)


def _poly(uvs: np.ndarray, idx, size: int) -> np.ndarray:
    return np.round(uvs[list(idx)] * size).astype(np.int32)


def paint_face(uvs: np.ndarray, size: int = 512) -> np.ndarray:
    """A soft, illustrated face texture painted in the canonical UV layout.

    It is deliberately stylised: the default companion should not look like a
    real person.
    """
    img = np.zeros((size, size, 3), np.uint8)
    img[:] = SKIN
    # Shade toward the face outline for some sense of volume.
    oval = _poly(uvs, T.FACE_OVAL, size)
    mask = np.zeros((size, size), np.uint8)
    cv2.fillPoly(mask, [oval], 255)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    t = np.clip(dist / (0.12 * size), 0, 1)[..., None]
    img = (SKIN_SHADE * (1 - t) + SKIN * t).astype(np.uint8)
    img = np.ascontiguousarray(img)

    for c in (50, 280):  # cheeks
        centre = tuple(np.round(uvs[c] * size).astype(int))
        blush = img.copy()
        cv2.circle(blush, centre, size // 18, (222, 160, 150), -1, cv2.LINE_AA)
        img = cv2.addWeighted(blush, 0.35, img, 0.65, 0)

    lips = np.vstack([_poly(uvs, T.OUTER_UPPER_LIP, size), _poly(uvs, T.OUTER_LOWER_LIP[::-1], size)])
    cv2.fillPoly(img, [lips], LIPS, cv2.LINE_AA)

    for upper, lower in ((T.RIGHT_EYE_UPPER, T.RIGHT_EYE_LOWER), (T.LEFT_EYE_UPPER, T.LEFT_EYE_LOWER)):
        eye = np.vstack([_poly(uvs, upper, size), _poly(uvs, lower[::-1], size)])
        eye_mask = np.zeros((size, size), np.uint8)
        cv2.fillPoly(eye_mask, [eye], 255, cv2.LINE_AA)
        white = img.copy()
        cv2.fillPoly(white, [eye], (244, 240, 234), cv2.LINE_AA)
        width = np.linalg.norm(uvs[upper[0]] - uvs[upper[-1]]) * size
        centre = tuple(np.round((uvs[upper[4]] + uvs[lower[4]]) / 2 * size).astype(int))
        cv2.circle(white, centre, int(width * 0.22), IRIS, -1, cv2.LINE_AA)
        cv2.circle(white, centre, int(width * 0.10), (25, 25, 30), -1, cv2.LINE_AA)
        cv2.circle(white, (centre[0] - int(width * 0.06), centre[1] - int(width * 0.06)),
                   max(1, int(width * 0.04)), (255, 255, 255), -1, cv2.LINE_AA)
        img = np.where(eye_mask[..., None] > 0, white, img)
        cv2.polylines(img, [_poly(uvs, upper, size)], False, (60, 45, 40), 2, cv2.LINE_AA)

    for brow in (T.RIGHT_BROW, T.LEFT_BROW):
        top, bottom = brow[:5], brow[5:]
        poly = np.vstack([_poly(uvs, top, size), _poly(uvs, bottom[::-1], size)])
        cv2.fillPoly(img, [poly], BROW, cv2.LINE_AA)

    for nostril in (98, 327):
        centre = tuple(np.round(uvs[nostril] * size).astype(int))
        cv2.ellipse(img, centre, (size // 70, size // 110), 0, 0, 360, (150, 105, 95), -1, cv2.LINE_AA)
    return cv2.GaussianBlur(img, (3, 3), 0)


def paint_backdrop(vertices: np.ndarray, size: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Head silhouette, hair and shoulders for the canonical face's backdrop card."""
    xy = vertices[:, :2]
    (xmin, ymin), (xmax, ymax) = xy.min(axis=0), xy.max(axis=0)
    w, h = xmax - xmin, ymax - ymin
    rect = np.array([[xmin - 0.7 * w, ymax + 0.45 * h], [xmax + 0.7 * w, ymax + 0.45 * h],
                     [xmax + 0.7 * w, ymin - 0.75 * h], [xmin - 0.7 * w, ymin - 0.75 * h]])
    rw, rh = rect[1, 0] - rect[0, 0], rect[0, 1] - rect[2, 1]
    W, Hh = size, int(size * rh / rw)

    def to_px(x, y):
        return int((x - rect[0, 0]) / rw * W), int((rect[0, 1] - y) / rh * Hh)

    img = np.zeros((Hh, W, 3), np.uint8)
    img[:] = (236, 226, 214)
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    # shoulders and neck
    sx, sy = to_px(cx, ymin - 0.35 * h)
    cv2.ellipse(img, (sx, sy + int(0.45 * Hh * 0.5)), (int(W * 0.42), int(Hh * 0.22)), 0, 180, 360, (120, 140, 168), -1, cv2.LINE_AA)
    nx0, ny0 = to_px(cx - 0.22 * w, cy)
    nx1, ny1 = to_px(cx + 0.22 * w, ymin - 0.45 * h)
    cv2.rectangle(img, (nx0, ny0), (nx1, ny1), tuple(int(c) for c in SKIN_SHADE), -1)
    # hair volume behind the head, then the head itself
    hx, hy = to_px(cx, cy + 0.12 * h)
    cv2.ellipse(img, (hx, hy), (int(0.66 * w / rw * W), int(0.66 * h / rh * Hh)), 0, 0, 360, HAIR, -1, cv2.LINE_AA)
    fx, fy = to_px(cx, cy)
    cv2.ellipse(img, (fx, fy), (int(0.52 * w / rw * W), int(0.5 * h / rh * Hh)), 0, 0, 360,
                tuple(int(c) for c in SKIN_SHADE), -1, cv2.LINE_AA)
    # ears
    for side in (-1, 1):
        ex, ey = to_px(cx + side * 0.5 * w, cy - 0.02 * h)
        cv2.ellipse(img, (ex, ey), (int(0.06 * w / rw * W), int(0.12 * h / rh * Hh)), 0, 0, 360,
                    tuple(int(c) for c in SKIN_SHADE), -1, cv2.LINE_AA)
    return cv2.GaussianBlur(img, (5, 5), 0), rect
