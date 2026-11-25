"""Anomaly Watch: python -m watch  (webcam)   or   python -m watch --demo  (synthetic room video).

The first few seconds are used to learn what normal looks like: keep the scene
empty, and switch lights on and off if you like. Then walk in.
"""
import argparse
from collections import deque

import cv2
import numpy as np

from .detectors import PCA, SHAPE, Threshold, prepare
from .scene import video

LEARN = 150


def overlay(frame_bgr, heat, alarm):
    h, w = frame_bgr.shape[:2]
    heat = cv2.resize((np.clip(heat / (heat.max() + 1e-9), 0, 1) * 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    colour = cv2.applyColorMap(heat, cv2.COLORMAP_INFERNO)
    out = cv2.addWeighted(frame_bgr, 0.65, colour, 0.35 if alarm else 0.0, 0)
    if alarm:
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), (60, 60, 255), 8)
    return out


def main():
    ap = argparse.ArgumentParser(prog="watch")
    ap.add_argument("--demo", action="store_true", help="use the synthetic room video instead of a webcam")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--components", type=int, default=8)
    a = ap.parse_args()

    if a.demo:
        source = (np.repeat((f * 255).astype(np.uint8)[..., None], 3, -1) for f, _ in video(2000))
        read = lambda: next(source, None)
    else:
        cap = cv2.VideoCapture(a.camera)
        if not cap.isOpened():
            raise SystemExit("camera unavailable: try --camera 1, or --demo")
        read = lambda: (lambda ok, f: f if ok else None)(*cap.read())

    learned, model, th = [], None, None
    history = deque(maxlen=300)
    while True:
        frame = read()
        if frame is None:
            break
        x = prepare(frame[..., ::-1])
        view = frame.copy()
        if model is None:
            learned.append(x)
            cv2.putText(view, f"learning normal... {len(learned)}/{LEARN}  (keep the scene empty)", (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 220, 255), 2)
            if len(learned) >= LEARN:
                model = PCA(a.components).fit(np.array(learned))
                th = Threshold().fit([model.score(v) for v in learned])
        else:
            s = model.score(x)
            alarm = th(s)
            history.append(s)
            view = overlay(view, model.heatmap(x), alarm)
            cv2.putText(view, f"{'ANOMALY' if alarm else 'normal'}  score {s / th.level:.2f}x threshold", (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 255) if alarm else (140, 230, 140), 2)
            graph = np.zeros((80, view.shape[1], 3), np.uint8)
            hs = np.array(history) / (th.level * 3)
            for i in range(1, len(hs)):
                x0, x1 = int((i - 1) * view.shape[1] / 300), int(i * view.shape[1] / 300)
                cv2.line(graph, (x0, 79 - int(min(hs[i - 1], 1) * 79)), (x1, 79 - int(min(hs[i], 1) * 79)), (126, 232, 200), 1)
            cv2.line(graph, (0, 79 - int(79 / 3)), (view.shape[1], 79 - int(79 / 3)), (90, 190, 255), 1)
            view = np.vstack([view, graph])
        cv2.imshow("Anomaly Watch  (L = relearn, Q = quit)", view)
        key = cv2.waitKey(30 if a.demo else 1) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("l"):
            learned, model = [], None
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
