"""Pygame window: play Connect Four against any self-play generation and see what it thinks."""
import threading
from pathlib import Path

import numpy as np
import pygame
import torch

from .game import COLS, ROWS, Board
from .mcts import search
from .net import PolicyValueNet, load

ROOT = Path(__file__).resolve().parent.parent
CELL, PANEL, TOP = 92, 350, 110
W, H = COLS * CELL + PANEL, ROWS * CELL + TOP + 20
BG, GRID, YOU, AI = (12, 14, 22), (34, 60, 120), (255, 200, 120), (90, 176, 255)
SIMS = 200


def best_generation():
    """The generation with the highest average tournament score (results/arena.json), if arena.py has run.

    The newest generation is not always the strongest: without a gate that keeps
    the previous network when the new one plays worse, self-play can drift.
    """
    import json
    path = ROOT / "results" / "arena.json"
    if not path.exists():
        return None
    progress = json.loads(path.read_text())["progress"]
    return int(max(progress, key=lambda g: sum(progress[g].values())))


class App:
    def __init__(self):
        pygame.init()
        torch.set_num_threads(1)
        pygame.display.set_caption("Four Zero — Connect Four learned from self-play")
        self.screen = pygame.display.set_mode((W, H))
        self.font = pygame.font.SysFont("consolas", 17)
        self.big = pygame.font.SysFont("consolas", 26, bold=True)
        self.gens = sorted(int(p.stem.split("_")[1]) for p in (ROOT / "models").glob("gen_*.pt"))
        best = best_generation()
        self.gen_i = self.gens.index(best) if best in self.gens else len(self.gens) - 1
        self.human = 1                           # +1: you move first (yellow)
        self.load_net()
        self.new_game()

    def load_net(self):
        if self.gens:
            self.net = load(ROOT / "models" / f"gen_{self.gens[self.gen_i]:02d}.pt")
        else:
            self.net = PolicyValueNet().eval()   # untrained: run python train.py first

    def new_game(self):
        self.board = Board()
        self.visits = np.zeros(COLS)
        self.prior, self.value = self.net.evaluate(self.board)
        self.thinking = False
        self.message = "your move" if self.human == 1 else "thinking..."
        if self.human != 1:
            self.ai_move()

    def ai_move(self):
        self.thinking = True
        board = self.board.copy()

        def work():
            counts = search(self.net, board, SIMS)
            self.visits = counts
            self.board.play(int(np.argmax(counts)))
            self.after_move()
            self.thinking = False

        threading.Thread(target=work, daemon=True).start()

    def after_move(self):
        b = self.board
        if b.winner is not None:
            self.message = "draw" if b.winner == 0 else ("you win!" if b.winner == self.human else "AI wins")
            return
        self.prior, self.value = self.net.evaluate(b)
        self.message = "your move" if b.player == self.human else "thinking..."

    def handle(self, e):
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and not self.thinking:
            c = e.pos[0] // CELL
            b = self.board
            if c < COLS and b.winner is None and b.player == self.human and c in b.legal():
                b.play(c)
                self.after_move()
                if b.winner is None:
                    self.ai_move()
        elif e.type == pygame.KEYDOWN and not self.thinking:
            if e.key == pygame.K_n:
                self.new_game()
            elif e.key == pygame.K_s:
                self.human = -self.human
                self.new_game()
            elif e.key in (pygame.K_LEFTBRACKET, pygame.K_RIGHTBRACKET) and self.gens:
                step = 1 if e.key == pygame.K_RIGHTBRACKET else -1
                self.gen_i = max(0, min(len(self.gens) - 1, self.gen_i + step))
                self.load_net()
                self.new_game()

    def render(self):
        s = self.screen
        s.fill(BG)
        b = self.board
        # the network's prior over columns, drawn above the board
        for c in range(COLS):
            h = int(self.prior[c] * 70)
            pygame.draw.rect(s, (60, 70, 96), (c * CELL + 20, TOP - 18 - h, CELL - 40, h))
        s.blit(self.font.render("network's first instinct for each column", True, (130, 140, 160)), (12, 8))
        pygame.draw.rect(s, GRID, (0, TOP, COLS * CELL, ROWS * CELL), border_radius=10)
        for r in range(ROWS):
            for c in range(COLS):
                v = b.at(r, c)
                colour = BG if v == 0 else (YOU if v == self.human else AI)
                centre = (c * CELL + CELL // 2, TOP + (ROWS - 1 - r) * CELL + CELL // 2)
                pygame.draw.circle(s, colour, centre, CELL // 2 - 9)
        x0 = COLS * CELL + 22
        gen = self.gens[self.gen_i] if self.gens else "untrained"
        win = (self.value + 1) / 2 if b.player != self.human else (1 - self.value) / 2
        lines = [("FOUR ZERO", (255, 200, 120), self.big), ("", None, None),
                 (f"opponent  generation {gen}", None, None), (f"search    {SIMS} simulations / move", None, None),
                 ("", None, None), (self.message, (126, 232, 200), self.big), ("", None, None),
                 (f"AI's estimate of its", None, None), (f"winning chances: {win:4.0%}", None, None), ("", None, None),
                 ("last search (visits)", None, None),
                 ("  ".join(f"{int(v)}" for v in self.visits), (180, 190, 210), None), ("", None, None),
                 ("click   drop a disc", None, None), ("n       new game", None, None), ("s       swap who starts", None, None),
                 ("[ ]     older / newer generation", None, None)]
        y = 20
        for text, colour, font in lines:
            f = font or self.font
            s.blit(f.render(text, True, colour or (180, 190, 210)), (x0, y))
            y += f.get_height() + 6
        pygame.display.flip()

    def run(self):
        clock = pygame.time.Clock()
        while True:
            clock.tick(30)
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    pygame.quit()
                    return
                self.handle(e)
            self.render()


def main():
    App().run()
