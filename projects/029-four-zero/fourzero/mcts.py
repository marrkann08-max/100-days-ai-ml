"""AlphaZero-style tree search (PUCT), guided by the network instead of random playouts.

Each simulation walks down the tree choosing the column with the highest
    Q + c * P * sqrt(N_parent) / (1 + N),
where Q is the average result so far, P the network's prior and N the visit
count. At a new position the network's value replaces a random playout, and its
policy becomes the prior for that position's children. After all simulations
the visit counts are the move probabilities: they are what self-play trains
the policy towards.
"""
import math

import numpy as np

from .game import COLS


class Node:
    __slots__ = ("prior", "N", "W", "children", "board")

    def __init__(self, board, prior):
        self.board = board
        self.prior = prior              # P for each of the 7 columns (0 for illegal ones)
        self.N = np.zeros(COLS)
        self.W = np.zeros(COLS)         # summed values, from the point of view of the player to move here
        self.children = {}


def search(net, board, sims=50, c_puct=1.5, noise=None, rng=None):
    """Run `sims` simulations from `board`; return visit counts over the 7 columns.

    noise=(alpha, eps) mixes Dirichlet noise into the root prior so self-play
    explores moves the network currently dislikes.
    """
    if board.winner is not None:
        raise ValueError("game is over")
    prior, _ = net.evaluate(board)
    if noise:
        alpha, eps = noise
        legal = board.legal()
        d = (rng or np.random.default_rng()).dirichlet([alpha] * len(legal))
        prior = prior.copy()
        prior[legal] = (1 - eps) * prior[legal] + eps * d
    root = Node(board, prior)
    for _ in range(sims):
        node, path = root, []
        while True:
            legal = node.board.legal()
            total = math.sqrt(node.N.sum() + 1)
            q = np.where(node.N > 0, node.W / np.maximum(node.N, 1), 0.0)
            u = q + c_puct * node.prior * total / (1 + node.N)
            mask = np.full(COLS, -np.inf)
            mask[legal] = 0
            a = int(np.argmax(u + mask))
            path.append((node, a))
            if a not in node.children:
                child_board = node.board.child(a)
                if child_board.winner is not None:
                    # the player who just moved won (or drew): value for the player to move in the child
                    value = 0.0 if child_board.winner == 0 else -1.0
                    node.children[a] = None
                else:
                    p, value = net.evaluate(child_board)
                    node.children[a] = Node(child_board, p)
                break
            child = node.children[a]
            if child is None:                                   # known terminal: re-score it
                child_board = node.board.child(a)
                value = 0.0 if child_board.winner == 0 else -1.0
                break
            node = child
        for n, a in reversed(path):                             # value is for the child's player to move
            value = -value                                      # ... so flip it for the parent
            n.N[a] += 1
            n.W[a] += value
    return root.N


def policy(counts, temperature=1.0):
    """Turn visit counts into move probabilities (temperature 0 = pick the most visited)."""
    if temperature == 0:
        p = np.zeros_like(counts)
        p[np.argmax(counts)] = 1.0
        return p
    c = counts ** (1 / temperature)
    return c / c.sum()


def az_player(net, sims=50):
    """A deterministic player for matches: search, then play the most visited column."""
    return lambda board: int(np.argmax(search(net, board, sims)))
