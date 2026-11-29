"""Connect Four rules, kept in plain Python lists because search calls them millions of times.

The board is 6 rows x 7 columns, row 0 at the bottom. Cells hold +1 (first
player), -1 (second player) or 0. `player` is whoever moves next.
"""
import numpy as np

ROWS, COLS = 6, 7
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


class Board:
    __slots__ = ("cells", "heights", "player", "moves", "winner")

    def __init__(self):
        self.cells = [0] * (ROWS * COLS)
        self.heights = [0] * COLS
        self.player = 1
        self.moves = 0
        self.winner = None            # None while playing, then +1, -1 or 0 for a draw

    def copy(self):
        b = Board.__new__(Board)
        b.cells, b.heights = self.cells[:], self.heights[:]
        b.player, b.moves, b.winner = self.player, self.moves, self.winner
        return b

    def legal(self):
        if self.winner is not None:
            return []
        return [c for c in range(COLS) if self.heights[c] < ROWS]

    def at(self, r, c):
        return self.cells[r * COLS + c]

    def play(self, c):
        """Drop a disc in column c (in place) and return self."""
        r = self.heights[c]
        if self.winner is not None or r >= ROWS:
            raise ValueError(f"illegal move {c}")
        self.cells[r * COLS + c] = self.player
        self.heights[c] = r + 1
        self.moves += 1
        if self.wins_at(r, c):
            self.winner = self.player
        elif self.moves == ROWS * COLS:
            self.winner = 0
        self.player = -self.player
        return self

    def child(self, c):
        return self.copy().play(c)

    def wins_at(self, r, c):
        """Does the disc at (r, c) complete four in a row?"""
        p = self.cells[r * COLS + c]
        for dr, dc in DIRECTIONS:
            n = 1
            for s in (1, -1):
                rr, cc = r + dr * s, c + dc * s
                while 0 <= rr < ROWS and 0 <= cc < COLS and self.cells[rr * COLS + cc] == p:
                    n += 1
                    rr += dr * s
                    cc += dc * s
            if n >= 4:
                return True
        return False

    def winning_moves(self, player):
        """Columns where `player` would win immediately if it were their turn."""
        out = []
        for c in range(COLS):
            r = self.heights[c]
            if r < ROWS:
                self.cells[r * COLS + c] = player
                if self.wins_at(r, c):
                    out.append(c)
                self.cells[r * COLS + c] = 0
        return out

    def encode(self):
        """Two 6x7 planes from the point of view of the player to move: my discs, their discs."""
        a = np.array(self.cells, dtype=np.float32).reshape(ROWS, COLS) * self.player
        return np.stack([(a == 1), (a == -1)]).astype(np.float32)

    def key(self):
        return (tuple(self.cells), self.player)

    def __str__(self):
        sym = {1: "X", -1: "O", 0: "."}
        rows = [" ".join(sym[self.at(r, c)] for c in range(COLS)) for r in range(ROWS - 1, -1, -1)]
        return "\n".join(rows + [" ".join(str(c) for c in range(COLS))])


def from_moves(moves):
    """Build a position from a string or list of column numbers, e.g. '3344'."""
    b = Board()
    for m in moves:
        b.play(int(m))
    return b
