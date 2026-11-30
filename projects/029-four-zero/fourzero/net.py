"""The network: one small CNN with two heads, as in AlphaZero.

Input  - the board as two 6x7 planes (my discs, their discs), always from the
         point of view of the player to move, so one network plays both sides.
Policy - 7 logits: which columns look promising (a prior for the search).
Value  - one number in [-1, 1]: how good the position is for the player to move.
"""
import numpy as np
import torch
from torch import nn

from .game import COLS, ROWS


class Block(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        y = torch.relu(self.b1(self.c1(x)))
        return torch.relu(x + self.b2(self.c2(y)))


class PolicyValueNet(nn.Module):
    def __init__(self, channels=32, blocks=2):          # small enough for ~1 ms per position on a CPU
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(2, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels), nn.ReLU())
        self.body = nn.Sequential(*[Block(channels) for _ in range(blocks)])
        self.policy = nn.Sequential(nn.Conv2d(channels, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(2 * ROWS * COLS, COLS))
        self.value = nn.Sequential(nn.Conv2d(channels, 1, 1), nn.ReLU(), nn.Flatten(), nn.Linear(ROWS * COLS, 64),
                                   nn.ReLU(), nn.Linear(64, 1), nn.Tanh())

    def forward(self, x):
        h = self.body(self.stem(x))
        return self.policy(h), self.value(h).squeeze(-1)

    @torch.inference_mode()
    def evaluate(self, board):
        """(prior over the 7 columns with illegal ones zeroed, value) for one position."""
        self.eval()
        logits, v = self(torch.from_numpy(board.encode())[None])
        logits = logits[0].numpy().astype(np.float64)
        legal = board.legal()
        p = np.zeros(COLS)
        z = logits[legal] - logits[legal].max()
        p[legal] = np.exp(z) / np.exp(z).sum()
        return p, float(v[0])


def save(net, path):
    torch.save(net.state_dict(), path)


def load(path):
    net = PolicyValueNet()
    net.load_state_dict(torch.load(path))
    return net.eval()
