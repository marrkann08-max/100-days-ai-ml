"""Turn 21 MediaPipe hand landmarks into a pose description that ignores where
the hand is, how big it is, how it's tilted, and which hand it is.

Landmarks: 0 = wrist, 1-4 thumb, 5-8 index, 9-12 middle, 13-16 ring, 17-20 pinky
(each finger: base knuckle -> ... -> tip).
"""
import numpy as np

WRIST, MIDDLE_BASE = 0, 9
TIPS = [4, 8, 12, 16, 20]
BASES = [2, 5, 9, 13, 17]


def normalise(landmarks, left_hand=False):
    """(21, 2|3) points -> (21, 2) centred on the wrist, palm length 1, palm pointing up."""
    p = np.asarray(landmarks, float)[:, :2].copy()
    if left_hand:
        p[:, 0] = -p[:, 0]                       # mirror so both hands look alike
    p -= p[WRIST]
    palm = p[MIDDLE_BASE]
    size = np.linalg.norm(palm)
    if size < 1e-9:
        return np.zeros_like(p)
    p /= size
    angle = -np.arctan2(palm[0], -palm[1])       # rotate so wrist -> middle knuckle points up (-y)
    c, s = np.cos(angle), np.sin(angle)
    return p @ np.array([[c, -s], [s, c]]).T


def features(landmarks, left_hand=False):
    """Normalised coordinates plus how far each fingertip reaches from the wrist."""
    p = normalise(landmarks, left_hand)
    reach = [np.linalg.norm(p[t]) for t in TIPS]
    spread = [np.linalg.norm(p[TIPS[i]] - p[TIPS[i + 1]]) for i in range(4)]
    return np.concatenate([p.ravel(), reach, spread])
