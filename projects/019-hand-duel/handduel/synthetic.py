"""A simple 2D hand model, for tests and benchmarks without a camera.

Each finger is a chain of three bones from its knuckle. "Curl" bends every
joint of the finger towards the palm. Poses are curl values per finger,
and every sample gets random rotation, scale, position, mirroring and jitter.
"""
import numpy as np

KNUCKLES = np.array([[-0.32, -0.25], [-0.25, -0.88], [-0.05, -1.0], [0.14, -0.95], [0.30, -0.82]])
BONES = np.array([[0.30, 0.25, 0.22], [0.38, 0.24, 0.20], [0.42, 0.27, 0.22], [0.38, 0.25, 0.21], [0.30, 0.20, 0.18]])
SPLAY = np.radians([-50, -12, 0, 10, 22])

# curl per finger (thumb, index, middle, ring, pinky): 0 = straight, 1 = fully bent
POSES = {
    "rock": [0.9, 1, 1, 1, 1],
    "paper": [0, 0, 0, 0, 0],
    "scissors": [0.9, 0, 0, 1, 1],
    "thumbs up": [0, 1, 1, 1, 1],
    "point": [0.9, 0, 1, 1, 1],
    "call me": [0, 1, 1, 1, 0],
}


def hand(curls, rng=None, jitter=0.02):
    """21 landmarks in MediaPipe order: wrist; thumb CMC, MCP, IP, tip; then MCP + 3 joints per finger."""
    rng = rng or np.random.default_rng()
    pts = [np.zeros(2), np.array([-0.18, -0.12])]              # wrist, thumb CMC
    for f in range(5):
        pos = KNUCKLES[f].copy()
        pts.append(pos.copy())                                  # MCP knuckle
        direction = SPLAY[f] + rng.normal(0, 0.05)
        bend = curls[f] * (1.4 if f else 1.3) + rng.normal(0, 0.06)
        side = 1                                                # every finger, thumb included, folds towards the palm
        for b in range(2 if f == 0 else 3):                     # thumb: IP + tip; fingers: PIP, DIP, tip
            direction += side * bend
            pos = pos + BONES[f, b] * np.array([np.sin(direction), -np.cos(direction)])
            pts.append(pos.copy())
    p = np.array(pts)
    return p + rng.normal(0, jitter, p.shape)


def sample(pose, rng):
    """One noisy 'camera view' of a pose: (21, 2) landmarks, plus whether it's a left hand."""
    curls = np.clip(np.array(POSES[pose]) + rng.normal(0, 0.25, 5), 0, 1)   # people never pose exactly
    p = hand(curls, rng, jitter=0.06)                                        # tracker noise
    left = bool(rng.random() < 0.5)
    if left:
        p[:, 0] = -p[:, 0]
    a = rng.uniform(-0.6, 0.6)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return p @ rot.T * rng.uniform(0.08, 0.3) + rng.uniform(0.2, 0.8, 2), left
