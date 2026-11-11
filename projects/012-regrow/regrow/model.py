"""A neural cellular automaton (after Mordvintsev et al., "Growing Neural Cellular Automata", Distill 2020).

Every cell holds 12 numbers: RGB, alpha ("am I alive?"), and 8 hidden values
the network can use however it likes, like chemical signals between cells.
Each step, every cell:
  1. perceives itself and its 8 neighbours through fixed Sobel filters,
  2. runs the same small network (36 -> 64 -> 12) to decide how to change,
  3. applies that change with probability 0.5 (cells aren't synchronised),
  4. dies if no cell nearby has alpha above 0.1.
Only the network weights are learned. Nothing tells a cell where it is.
"""
import numpy as np
import torch
import torch.nn.functional as F

CHANNELS = 12
HIDDEN = 64

_IDENT = torch.tensor([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=torch.float32)
_SOBEL_X = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32) / 8
_SOBEL_Y = _SOBEL_X.T


class CellularAutomaton(torch.nn.Module):
    def __init__(self, channels=CHANNELS, hidden=HIDDEN, fire_rate=0.5):
        super().__init__()
        self.channels = channels
        self.fire_rate = fire_rate
        kernels = torch.stack([_IDENT, _SOBEL_X, _SOBEL_Y])                 # (3, 3, 3)
        self.register_buffer("kernels", kernels.repeat(channels, 1, 1)[:, None])   # (3C, 1, 3, 3)
        self.dense1 = torch.nn.Conv2d(3 * channels, hidden, 1)
        self.dense2 = torch.nn.Conv2d(hidden, channels, 1, bias=False)
        torch.nn.init.zeros_(self.dense2.weight)                             # start by doing nothing

    def perceive(self, x):
        return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="circular"), self.kernels, groups=self.channels)

    @staticmethod
    def alive(x):
        return F.max_pool2d(F.pad(x[:, 3:4], (1, 1, 1, 1), mode="circular"), 3, stride=1) > 0.1

    def forward(self, x, steps=1, damage=None):
        for _ in range(steps):
            pre = self.alive(x)
            dx = self.dense2(F.relu(self.dense1(self.perceive(x))))
            fire = (torch.rand_like(x[:, :1]) <= self.fire_rate).float()
            x = x + dx * fire
            x = x * (pre & self.alive(x)).float()
        return x


def seed(batch, size, channels=CHANNELS):
    """One live cell in the middle of an empty grid."""
    x = torch.zeros(batch, channels, size, size)
    x[:, 3:, size // 2, size // 2] = 1.0
    return x


def rgba(x):
    """Picture from the state: first four channels, clipped to [0, 1]."""
    return x[:, :4].clamp(0, 1)


def to_image(x):
    """(H, W, 3) uint8 array, composited over white, for the first item of a batch."""
    a = rgba(x)[0].permute(1, 2, 0).detach().cpu().numpy()
    rgb = 1.0 - a[..., 3:4] + a[..., :3]            # premultiplied colour over white
    return (rgb.clip(0, 1) * 255).astype("uint8")


def hidden_image(x, channel):
    """(H, W, 3) uint8 heat map of hidden channel 0..7 (state channel 4 + channel), dead cells black.

    Blue is negative, orange is positive, scaled by the largest magnitude on screen.
    """
    h = x[0, 4 + channel].detach().cpu().numpy()
    alive = (x[0, 3].detach().cpu().numpy() > 0.1)[..., None]
    m = float(abs(h).max()) or 1.0
    t = (h / m)[..., None]
    pos = np.array([255, 150, 60]) * t.clip(0, 1)
    neg = np.array([70, 140, 255]) * (-t).clip(0, 1)
    return ((pos + neg + 18) * alive).clip(0, 255).astype("uint8")


def damage_circle(x, cx, cy, radius):
    """Zero every channel inside a circle (in grid cells)."""
    _, _, h, w = x.shape
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= radius ** 2
    x = x.clone()
    x[..., mask] = 0
    return x
