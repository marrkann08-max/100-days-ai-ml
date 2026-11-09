"""Built-in shapes, each a closed path centred on the origin, about 1 unit across."""
import numpy as np

_T = np.linspace(0, 2 * np.pi, 400, endpoint=False)


def heart():
    x = 16 * np.sin(_T) ** 3
    y = 13 * np.cos(_T) - 5 * np.cos(2 * _T) - 2 * np.cos(3 * _T) - np.cos(4 * _T)
    return np.column_stack([x, -y]) / 34


def star(points=5, inner=0.38):
    angles = np.linspace(-np.pi / 2, 1.5 * np.pi, 2 * points, endpoint=False)
    radii = np.where(np.arange(2 * points) % 2 == 0, 0.5, 0.5 * inner)
    return np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])


def square():
    return np.array([[-0.4, -0.4], [0.4, -0.4], [0.4, 0.4], [-0.4, 0.4]])


def infinity():
    s = np.sin(_T)
    return np.column_stack([0.5 * np.cos(_T) / (1 + s ** 2), 0.5 * s * np.cos(_T) / (1 + s ** 2)])


def maple():
    # A leaf in polar form: lobes from a cosine series, with a stem notch.
    r = 0.25 + 0.17 * np.abs(np.sin(2.5 * _T)) ** 0.6 + 0.08 * np.abs(np.sin(7.5 * _T)) ** 2
    return np.column_stack([r * np.cos(_T - np.pi / 2), r * np.sin(_T - np.pi / 2) - 0.05])


def cat():
    # Head outline with two pointed ears, drawn as a polygon.
    return np.array([
        [-0.38, 0.05], [-0.42, -0.42], [-0.18, -0.24], [0.0, -0.28], [0.18, -0.24],
        [0.42, -0.42], [0.38, 0.05], [0.30, 0.25], [0.12, 0.36], [-0.12, 0.36], [-0.30, 0.25],
    ])


SHAPES = {"heart": heart, "star": star, "maple": maple, "cat": cat,
          "infinity": infinity, "square": square}
