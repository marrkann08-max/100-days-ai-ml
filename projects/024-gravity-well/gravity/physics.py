"""Newtonian gravity with a symplectic (velocity Verlet / leapfrog) integrator.

Units: G = 1. Leapfrog conserves energy far better over long runs than simple
Euler steps, which slowly spiral planets outwards or inwards.
"""
import numpy as np

SOFTEN = 1e-3          # avoids infinite force when two bodies touch


def accelerations(pos, mass):
    d = pos[None, :, :] - pos[:, None, :]                     # d[i, j] = r_j - r_i
    r2 = (d ** 2).sum(-1) + SOFTEN ** 2
    np.fill_diagonal(r2, np.inf)
    return (d * (mass[None, :, None] / r2[..., None] ** 1.5)).sum(1)


def step(pos, vel, mass, dt):
    a = accelerations(pos, mass)
    vel = vel + 0.5 * dt * a
    pos = pos + dt * vel
    vel = vel + 0.5 * dt * accelerations(pos, mass)
    return pos, vel


def simulate(pos, vel, mass, dt, steps, every=1):
    pos, vel, mass = np.array(pos, float), np.array(vel, float), np.asarray(mass, float)
    path_p, path_v = [pos.copy()], [vel.copy()]
    for i in range(1, steps + 1):
        pos, vel = step(pos, vel, mass, dt)
        if i % every == 0:
            path_p.append(pos.copy())
            path_v.append(vel.copy())
    return np.array(path_p), np.array(path_v)


def energy(pos, vel, mass):
    kinetic = 0.5 * (mass * (vel ** 2).sum(-1)).sum()
    d = np.linalg.norm(pos[None] - pos[:, None], axis=-1)
    iu = np.triu_indices(len(mass), 1)
    potential = -(mass[iu[0]] * mass[iu[1]] / np.sqrt(d[iu] ** 2 + SOFTEN ** 2)).sum()
    return kinetic + potential
