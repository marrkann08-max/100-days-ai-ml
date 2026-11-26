"""From photo to grid: find the puzzle, straighten it, read each cell."""
import pickle
from pathlib import Path

import cv2
import numpy as np
from sklearn.neural_network import MLPClassifier

from .photo import TRAIN_FONTS, cell_features, digit_samples

MODEL = Path(__file__).resolve().parent.parent / "models" / "digits.pkl"
WARP = 450                       # straightened grid size in pixels (50 per cell)


def find_grid(gray):
    """Corners (tl, tr, br, bl) of the biggest four-sided shape: the puzzle's outer border."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 7)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.contourArea(approx) > gray.size * 0.1:
            return order_corners(approx.reshape(4, 2).astype(np.float32))
    return None


def order_corners(p):
    s, d = p.sum(1), np.diff(p, axis=1).ravel()
    return np.array([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]], np.float32)


def straighten(gray, corners):
    target = np.float32([[0, 0], [WARP, 0], [WARP, WARP], [0, WARP]])
    m = cv2.getPerspectiveTransform(corners, target)
    return cv2.warpPerspective(gray, m, (WARP, WARP)), m


def cells(flat):
    step = WARP // 9
    return [[flat[r * step:(r + 1) * step, c * step:(c + 1) * step] for c in range(9)] for r in range(9)]


def train_model(per_digit=400, seed=0):
    x, y = digit_samples(TRAIN_FONTS, per_digit, np.random.default_rng(seed))
    return MLPClassifier((128,), max_iter=60, random_state=seed).fit(x, y)


def load_model():
    if MODEL.exists():
        return pickle.loads(MODEL.read_bytes())
    print("training the digit reader on 10 Windows fonts (about 20 s, first run only)...")
    m = train_model()
    MODEL.parent.mkdir(exist_ok=True)
    MODEL.write_bytes(pickle.dumps(m))
    return m


def locate(gray):
    """Perspective matrix from the photo to a straight 450 x 450 grid, or None.

    The biggest four-sided shape is often the sheet of paper, not the grid. So:
    straighten that, then look inside it for the grid's own thick border and
    straighten again. If the inner border isn't found, the outer shape was the grid.
    """
    corners = find_grid(gray)
    if corners is None:
        return None
    flat, m = straighten(gray, corners)
    inner = find_grid(flat)
    if inner is not None:
        area = cv2.contourArea(inner)
        if 0.5 * WARP * WARP < area < 0.97 * WARP * WARP:
            _, m2 = straighten(flat, inner)
            m = m2 @ m
    return m


def read(gray, model):
    """(grid of digits with 0 = empty, perspective matrix) or (None, None)."""
    m = locate(gray)
    if m is None:
        return None, None
    flat = cv2.warpPerspective(gray, m, (WARP, WARP))
    feats = np.array([cell_features(c) for row in cells(flat) for c in row])
    empty = feats.sum(1) == 0
    pred = model.predict(feats)
    pred[empty] = 0
    return pred.reshape(9, 9), m


def read_and_repair(gray, model, max_fixes=3, max_tries=40):
    """Read the grid, then let sudoku's rules check the reading.

    A misread digit usually breaks the puzzle: a repeat in a row, or no
    solution, or several. If the grid doesn't have exactly one solution, try
    swapping the least confident readings for the classifier's next-best guess
    until it does. Returns (grid, solution or None, perspective matrix, fixes made).
    """
    from itertools import combinations

    from .solver import solve

    m = locate(gray)
    if m is None:
        return None, None, None, []
    flat = cv2.warpPerspective(gray, m, (WARP, WARP))
    feats = np.array([cell_features(c) for row in cells(flat) for c in row])
    empty = feats.sum(1) == 0
    proba = model.predict_proba(feats)
    classes = model.classes_
    grid = classes[np.argmax(proba, 1)]
    grid[empty] = 0
    grid = grid.reshape(9, 9)
    solution, count = solve(grid)
    if count == 1:
        return grid, solution, m, []
    # candidate fixes: (confidence, cell index, alternative digit), least confident first
    filled = np.flatnonzero(~empty)
    order = np.argsort(proba[filled].max(1))
    options = []
    for i in filled[order][:8]:
        ranked = np.argsort(-proba[i])
        alt = [int(classes[j]) for j in ranked[1:3] if classes[j] != 0]
        options += [(i, a) for a in alt]
    tries = 0
    for k in range(1, max_fixes + 1):
        for combo in combinations(options, k):
            cells_changed = [i for i, _ in combo]
            if len(set(cells_changed)) < k:
                continue
            g = grid.copy().ravel()
            for i, a in combo:
                g[i] = a
            g = g.reshape(9, 9)
            sol, cnt = solve(g)
            tries += 1
            if cnt == 1:
                fixes = [(int(i // 9), int(i % 9), int(grid.ravel()[i]), a) for i, a in combo]
                return g, sol, m, fixes
            if tries >= max_tries * k:
                break
    return grid, None, m, []


def draw_solution(photo_bgr, puzzle, solution, m):
    """Write the missing digits back onto the photo, in perspective."""
    step = WARP // 9
    layer = np.zeros((WARP, WARP, 3), np.uint8)
    for r in range(9):
        for c in range(9):
            if puzzle[r, c] == 0:
                cv2.putText(layer, str(solution[r, c]), (c * step + 15, r * step + 37), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                            (40, 140, 255), 2, cv2.LINE_AA)
    h, w = photo_bgr.shape[:2]
    back = cv2.warpPerspective(layer, np.linalg.inv(m), (w, h))
    mask = back.any(-1)
    out = photo_bgr.copy()
    out[mask] = back[mask]
    return out
