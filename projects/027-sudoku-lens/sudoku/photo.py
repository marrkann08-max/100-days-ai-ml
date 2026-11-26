"""Fake 'phone photos' of printed sudokus: perspective, uneven light, blur, noise, a table behind."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = Path("C:/Windows/Fonts")
TRAIN_FONTS = ["arial.ttf", "times.ttf", "verdana.ttf", "georgia.ttf", "cour.ttf", "consola.ttf",
               "calibri.ttf", "tahoma.ttf", "trebuc.ttf", "segoeui.ttf"]
TEST_FONTS = ["bahnschrift.ttf", "constan.ttf", "corbel.ttf", "Candara.ttf"]      # never seen in training


def font(name, size):
    path = FONTS / name
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default(size=size)


def render_grid(puzzle, font_name, size=540):
    cell = size // 9
    img = Image.new("L", (size + 20, size + 20), 250)
    d = ImageDraw.Draw(img)
    f = font(font_name, int(cell * 0.62))
    for i in range(10):
        w = 4 if i % 3 == 0 else 1
        d.line([(10 + i * cell, 10), (10 + i * cell, 10 + 9 * cell)], fill=20, width=w)
        d.line([(10, 10 + i * cell), (10 + 9 * cell, 10 + i * cell)], fill=20, width=w)
    for r in range(9):
        for c in range(9):
            if puzzle[r, c]:
                d.text((10 + c * cell + cell / 2, 10 + r * cell + cell / 2), str(puzzle[r, c]), fill=15, font=f, anchor="mm")
    return np.asarray(img)


def photograph(puzzle, font_name, rng, out_size=(800, 600), tilt=0.12):
    """Place the printed grid on a table with a random perspective and lighting."""
    sheet = render_grid(puzzle, font_name)
    h, w = sheet.shape
    W, H = out_size
    scale = rng.uniform(0.55, 0.75) * H / h
    cx, cy = W / 2 + rng.uniform(-60, 60), H / 2 + rng.uniform(-30, 30)
    corners = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]]) * scale
    ang = rng.uniform(-0.25, 0.25)
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    corners = corners @ rot.T
    corners += rng.uniform(-tilt, tilt, (4, 2)) * h * scale            # perspective: each corner nudged
    dst = (corners + [cx, cy]).astype(np.float32)
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), dst)
    table = np.full((H, W), rng.uniform(90, 150))
    table += rng.normal(0, 8, (H, W))
    warped = cv2.warpPerspective(sheet.astype(np.float32), m, (W, H), borderValue=-1)
    img = np.where(warped >= 0, warped, table)
    yy, xx = np.mgrid[0:H, 0:W]
    light = 0.75 + 0.35 * np.exp(-((xx - rng.uniform(0, W)) ** 2 + (yy - rng.uniform(0, H)) ** 2) / (2 * 400 ** 2))
    img = img * light
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.6, 1.4))
    img = img + rng.normal(0, rng.uniform(2, 6), img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), dst


def digit_samples(font_names, per_digit, rng, size=28):
    """Augmented crops of single printed digits (and empty cells, label 0), like the reader produces."""
    x, y = [], []
    for label in range(10):
        for _ in range(per_digit):
            cell = np.full((60, 60), 245.0)
            if label:
                img = Image.fromarray(cell.astype(np.uint8))
                d = ImageDraw.Draw(img)
                f = font(font_names[rng.integers(len(font_names))], int(rng.uniform(30, 42)))
                d.text((30 + rng.normal(0, 2.5), 30 + rng.normal(0, 2.5)), str(label), fill=int(rng.uniform(0, 60)), font=f, anchor="mm")
                cell = np.asarray(img, float)
            if rng.random() < 0.5:                                         # bits of grid line at the edges
                cell[:, : int(rng.integers(0, 4))] = 30
            if rng.random() < 0.5:
                cell[: int(rng.integers(0, 4)), :] = 30
            ang = rng.normal(0, 4)
            m = cv2.getRotationMatrix2D((30, 30), ang, rng.uniform(0.9, 1.1))
            cell = cv2.warpAffine(cell, m, (60, 60), borderValue=245)
            cell = cv2.GaussianBlur(cell, (0, 0), rng.uniform(0.3, 1.2)) + rng.normal(0, 6, cell.shape)
            x.append(cell_features(np.clip(cell, 0, 255).astype(np.uint8), size))
            y.append(label)
    return np.array(x), np.array(y)


def cell_features(cell, size=28):
    """Crop away the border (grid lines), threshold, centre the ink, resize."""
    h, w = cell.shape
    inner = cell[int(h * 0.12):int(h * 0.88), int(w * 0.12):int(w * 0.88)]
    ih, iw = inner.shape
    dark = inner < np.median(inner) - 40                                   # ink is much darker than the paper
    if dark.mean() < 0.015:
        return np.zeros(size * size)                                       # empty cell
    ink = dark.astype(np.uint8) * 255
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink)
    # the digit is the biggest blob that doesn't run along the cell's edge (those are grid-line slivers)
    best, best_area = None, inner.size * 0.02
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        edge_line = (x == 0 or y == 0 or x + bw == iw or y + bh == ih) and min(bw, bh) <= 4
        if not edge_line and area > best_area:
            best, best_area = i, area
    if best is not None:
        big = best
        if True:
            x, y, bw, bh = stats[big, :4]
            digit = (lab[y:y + bh, x:x + bw] == big).astype(np.uint8) * 255
            side = max(bw, bh)
            pad = np.zeros((side, side), np.uint8)
            pad[(side - bh) // 2:(side - bh) // 2 + bh, (side - bw) // 2:(side - bw) // 2 + bw] = digit
            out = cv2.resize(pad, (size - 8, size - 8), interpolation=cv2.INTER_AREA)
            return np.pad(out, 4).ravel() / 255.0
    return np.zeros(size * size)
