"""How precise is head tracking from a single webcam?

Places a virtual viewer at known positions, projects their two irises into a
640 x 480 camera exactly like the real one would, adds landmark noise of a few
pixels, and runs the same eye_from_landmarks() the app uses. Reports the error
in centimetres for depth (z) and sideways (x). Writes results/accuracy.md.
"""
from pathlib import Path

import numpy as np

from holo_window.config import Settings
from holo_window.geometry import LEFT_IRIS, RIGHT_IRIS, eye_from_landmarks, focal_length

W, H = 640, 480
DISTANCES = [40, 50, 60, 80, 100, 120]
NOISE_PX = [0.5, 1.0, 2.0]
TRIALS = 2000


def landmarks_for(eye, settings, rng, noise_px):
    """478 normalised landmarks with only the two irises filled in, as MediaPipe would report them."""
    f = focal_length(W, settings.fov)
    x, y, z = eye
    pts = np.zeros((478, 3))
    for idx, side in ((LEFT_IRIS, -1), (RIGHT_IRIS, 1)):
        # The camera image is mirrored, so the viewer's x maps to -u.
        ex = -(x + side * settings.ipd / 2)
        ey = settings.camera_y - y
        u = W / 2 + f * ex / z + rng.normal(0, noise_px)
        v = H / 2 + f * ey / z + rng.normal(0, noise_px)
        pts[idx] = u / W, v / H, 0.0
    return pts


def main():
    settings = Settings()
    rng = np.random.default_rng(0)
    rows = []
    for noise in NOISE_PX:
        for d in DISTANCES:
            true = np.array([8.0, 2.0, d])
            est = np.array([eye_from_landmarks(landmarks_for(true, settings, rng, noise), (W, H), settings)
                            for _ in range(TRIALS)])
            err = est - true
            rows.append((noise, d, np.abs(err[:, 2]).mean(), np.abs(err[:, 0]).mean(), err[:, 2].mean()))
    lines = ["# Tracking accuracy (simulated)", "",
             f"Viewer 8 cm right of centre, iris landmarks jittered by Gaussian noise, {TRIALS} trials per cell, "
             f"{W} x {H} camera with a {Settings().fov:.0f}° field of view.", "",
             "| Landmark noise | Distance | Depth error | Sideways error | Depth bias |",
             "| ---: | ---: | ---: | ---: | ---: |"]
    lines += [f"| {n} px | {d} cm | {z:.2f} cm | {x:.2f} cm | {b:+.2f} cm |" for n, d, z, x, b in rows]
    out = Path(__file__).with_name("results")
    out.mkdir(exist_ok=True)
    (out / "accuracy.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[-len(rows):]))


if __name__ == "__main__":
    main()
