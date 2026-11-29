"""Opponents with no learning, used to measure how strong the self-taught player gets.

random  - any legal column
greedy  - wins if it can, blocks if it must, never hands the opponent a win on
          top of its own disc; otherwise prefers central columns
rollout - classic Monte Carlo tree search (UCT): no knowledge of the game at all,
          it judges a position by finishing it with random moves many times
"""
import math
import random

from .game import COLS

CENTRE_ORDER = [3, 2, 4, 1, 5, 0, 6]


def random_player(seed=None):
    rng = random.Random(seed)
    return lambda board: rng.choice(board.legal())


def safe_moves(board):
    """Legal moves that don't let the opponent win by playing on top of them."""
    out = []
    for c in board.legal():
        child = board.child(c)
        if child.winner is not None or not child.winning_moves(child.player):
            out.append(c)
    return out


def greedy_player(seed=None):
    rng = random.Random(seed)

    def move(board):
        wins = board.winning_moves(board.player)
        if wins:
            return wins[0]
        blocks = board.winning_moves(-board.player)
        if blocks:
            return blocks[0]
        options = safe_moves(board) or board.legal()
        best = min(CENTRE_ORDER.index(c) for c in options)
        near = [c for c in options if CENTRE_ORDER.index(c) <= best + 1]   # a little variety
        return rng.choice(near)

    return move


class _Node:
    __slots__ = ("children", "visits", "wins", "untried")

    def __init__(self, board):
        self.children = {}
        self.visits = 0
        self.wins = 0.0                 # from the point of view of the player who moved INTO this node
        self.untried = board.legal()


def rollout_player(sims=200, c=1.4, seed=None):
    """UCT with uniformly random playouts."""
    rng = random.Random(seed)

    def move(board):
        root = _Node(board)
        for _ in range(sims):
            node, b, path = root, board.copy(), [root]
            while not node.untried and node.children:                     # selection
                logn = math.log(node.visits)
                col, node = max(node.children.items(),
                                key=lambda kv: kv[1].wins / kv[1].visits + c * math.sqrt(logn / kv[1].visits))
                b.play(col)
                path.append(node)
            if node.untried:                                               # expansion
                col = node.untried.pop(rng.randrange(len(node.untried)))
                b.play(col)
                child = _Node(b)
                node.children[col] = child
                node, path = child, path + [child]
            mover = -b.player                                              # who made the last move
            while b.winner is None:                                        # random playout
                b.play(rng.choice(b.legal()))
            for n in reversed(path):                                       # backup, leaf to root
                n.visits += 1
                if b.winner == 0:
                    n.wins += 0.5
                elif b.winner == mover:
                    n.wins += 1
                mover = -mover
        return max(root.children.items(), key=lambda kv: kv[1].visits)[0]

    return move


def play_game(first, second, board=None):
    """Play first (X) against second (O). Returns +1 if first wins, -1 if second wins, 0 for a draw."""
    from .game import Board
    b = board or Board()
    players = {1: first, -1: second}
    while b.winner is None:
        b.play(players[b.player](b))
    return b.winner


assert len(CENTRE_ORDER) == COLS
