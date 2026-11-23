"""Searching for periodic three-body orbits.

Three equal masses (m = 1). To keep the search small, starting conditions use
a symmetry shared by many known orbits, including the figure-eight:

    body 1 at (-x, 0), body 2 at (+x, 0), body 3 at the origin
    bodies 1 and 2 move with velocity (vx, vy), body 3 with (-2vx, -2vy)

so total momentum is zero and the centre of mass stays still. That leaves
three numbers (x, vx, vy) plus the period T to find.

Score = how far the system is from its starting state after time T (positions
and velocities). A score of zero means the motion repeats forever. Each
candidate counts as its best match over times in [T/2, 1.5 T], which makes
the landscape far easier to search.

Search: a cross-entropy method (sample, keep the best, refit), then polishing
with Nelder-Mead from SciPy.
"""
import numpy as np
from scipy.optimize import minimize

from .physics import simulate

MASS = np.ones(3)
DT = 0.002


def initial_state(x, vx, vy):
    pos = np.array([[-x, 0.0], [x, 0.0], [0.0, 0.0]])
    vel = np.array([[vx, vy], [vx, vy], [-2 * vx, -2 * vy]])
    return pos, vel


def return_error(params, dt=DT):
    """(error, best period): distance between start state and the state at its closest return."""
    x, vx, vy, period = params
    if not (0.3 < x < 1.5 and 0.5 < period < 12):
        return 1e3, period
    pos0, vel0 = initial_state(x, vx, vy)
    steps = int(1.5 * period / dt)
    every = 5
    p, v = simulate(pos0, vel0, MASS, dt, steps, every)
    t = np.arange(len(p)) * dt * every
    window = (t > 0.5 * period)
    if np.abs(p).max() > 10:                           # flew apart
        return 1e2, period
    err = np.sqrt(((p - pos0) ** 2).sum((1, 2)) + ((v - vel0) ** 2).sum((1, 2)))
    err = np.where(window, err, np.inf)
    i = int(np.argmin(err))
    return float(err[i]), float(t[i])


def cross_entropy(rng, iters=12, pop=40, log=None):
    mean = np.array([1.0, 0.35, 0.5, 6.0])
    std = np.array([0.3, 0.3, 0.3, 2.5])
    low, high = np.array([0.35, -1.0, -1.0, 1.0]), np.array([1.45, 1.0, 1.0, 11.5])
    best = (np.inf, None)
    for it in range(iters):
        cand = np.clip(mean + std * rng.standard_normal((pop, 4)), low, high)
        scores = np.array([return_error(c)[0] for c in cand])
        order = np.argsort(scores)
        if scores[order[0]] < best[0]:
            best = (float(scores[order[0]]), cand[order[0]].copy())
        elite = cand[order[: pop // 5]]
        mean, std = elite.mean(0), elite.std(0) + 1e-3
        if log:
            log(it, scores[order[0]], mean)
    return best


def polish(params):
    res = minimize(lambda p: return_error(p)[0], params, method="Nelder-Mead",
                   options={"xatol": 1e-7, "fatol": 1e-8, "maxiter": 600})
    err, period = return_error(res.x)
    out = res.x.copy()
    out[3] = period
    return err, out


def find_orbits(n_starts=6, seed=0, log=print):
    rng = np.random.default_rng(seed)
    found = []
    for s in range(n_starts):
        score, params = cross_entropy(rng)
        err, refined = polish(params)
        log(f"start {s}: rough error {score:.3f} -> polished {err:.2e}   x={refined[0]:.5f} vx={refined[1]:.5f} "
            f"vy={refined[2]:.5f} T={refined[3]:.4f}")
        found.append((err, refined))
    return sorted(found, key=lambda f: f[0])


def stability(params, kick=1e-4, periods=10, seed=0):
    """Periods until a slightly nudged copy drifts noticeably (distance > 0.1) from the exact orbit."""
    x, vx, vy, period = params
    pos, vel = initial_state(x, vx, vy)
    rng = np.random.default_rng(seed)
    pert = vel + rng.normal(0, kick, vel.shape)
    pert -= pert.mean(0)                                # keep total momentum zero
    steps = int(periods * period / DT)
    a, _ = simulate(pos, vel, MASS, DT, steps, every=20)
    b, _ = simulate(pos, pert, MASS, DT, steps, every=20)
    gap = np.linalg.norm(a - b, axis=-1).max(-1)
    over = np.flatnonzero(gap > 0.1)
    return periods if len(over) == 0 else over[0] * 20 * DT / period
