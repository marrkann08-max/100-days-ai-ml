"""The classifier: a small multilayer perceptron (784 -> 256 -> 128 -> 12) from scikit-learn.

Trained in about 15 seconds on 6,000 synthetic doodles (40% of them cut off
part-way, so it can guess early) and cached in models/.
It can also learn from your own drawings: each one you label is copied 30
times with small random distortions and the network takes a few extra
training steps on them (partial_fit), so it adapts without starting over.
"""
import pickle
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPClassifier

from .doodles import CLASSES, dataset, first_part, rasterise

CACHE = Path(__file__).resolve().parent.parent / "models" / "mlp.pkl"


def train(per_class=500, seed=0, partial_share=0.4):
    x, y = dataset(per_class, seed, partial_share)
    model = MLPClassifier((256, 128), max_iter=40, early_stopping=True, random_state=seed)
    model.fit(x, y)
    return model


def load_or_train(log=print):
    if CACHE.exists():
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    log("training on 6,000 synthetic doodles (about 15 s, only the first time)...")
    model = train()
    CACHE.parent.mkdir(exist_ok=True)
    with open(CACHE, "wb") as f:
        pickle.dump(model, f)
    return model


def guess(model, stroke_list, top=5):
    """[(class name, probability)] for a drawing given as a list of (n, 2) point arrays."""
    if not stroke_list or sum(len(s) for s in stroke_list) < 2:
        return []
    p = model.predict_proba(rasterise(stroke_list).ravel()[None])[0]
    order = np.argsort(-p)[:top]
    return [(CLASSES[i], float(p[i])) for i in order]


def jitter(stroke_list, rng):
    """A slightly distorted copy of a drawing: rotation, scale, shear, shake."""
    pts = np.vstack(stroke_list)
    centre = (pts.min(0) + pts.max(0)) / 2
    span = max((pts.max(0) - pts.min(0)).max(), 1e-6)
    a = rng.normal(0, 0.12)
    m = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.array([[1, rng.normal(0, 0.08)], [0, 1]])
    m = m * rng.uniform(0.85, 1.15, 2)
    return [((s - centre) @ m.T) + rng.normal(0, span * 0.006, s.shape) for s in stroke_list]


def teach(model, stroke_list, label, copies=30, rounds=5, seed=None, rehearse=20):
    """Learn one labelled drawing without forgetting the rest.

    Training only on the new copies drags every output towards `label`: after 5
    upside-down houses it called 92% of normal doodles "house" (see rotation.py).
    So each round also replays `rehearse` fresh synthetic doodles per class,
    reminding it what everything else looks like. rehearse=0 is the old behaviour.
    """
    rng = np.random.default_rng(seed)
    x = np.array([rasterise(jitter(stroke_list, rng)).ravel() for _ in range(copies)])
    y = np.full(copies, CLASSES.index(label))
    if rehearse:
        from .doodles import dataset
        old_x, old_y = dataset(rehearse, int(rng.integers(1 << 30)), 0.4)
        x, y = np.vstack([x, old_x]), np.concatenate([y, old_y])
    model.early_stopping = False          # partial_fit can't hold data back for validation
    if getattr(model, "best_loss_", None) is None:
        model.best_loss_ = min(model.loss_curve_)   # not recorded when trained with early stopping
    for _ in range(rounds):
        model.partial_fit(x, y)
    return model


def partial(stroke_list, fraction):
    return first_part(stroke_list, fraction)
