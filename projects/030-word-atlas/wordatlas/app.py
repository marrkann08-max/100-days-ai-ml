"""Pygame window: type a word to map its neighbourhood, or three words to solve an analogy."""
from pathlib import Path

import numpy as np
import pygame

from .vectors import Vectors

ROOT = Path(__file__).resolve().parent.parent
W, H, PANEL = 1180, 720, 340
MAP = W - PANEL
BG, INK, MUTED, ACCENT, GOLD = (12, 14, 22), (205, 212, 226), (120, 130, 150), (90, 176, 255), (255, 200, 120)
NEIGHBOURS = 24


def project(m):
    """2D PCA of a few vectors, scaled to fill the map."""
    c = m - m.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    p = c @ vt[:2].T
    span = np.abs(p).max(0)
    p = p / np.where(span > 0, span, 1)
    return np.column_stack([MAP / 2 + p[:, 0] * (MAP / 2 - 90), H / 2 - 40 + p[:, 1] * (H / 2 - 110)])


class App:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Word Atlas — word2vec, trained from scratch on Wikipedia")
        self.screen = pygame.display.set_mode((W, H))
        self.font = pygame.font.SysFont("consolas", 16)
        self.word_font = pygame.font.SysFont("segoeui", 17)
        self.big = pygame.font.SysFont("consolas", 24, bold=True)
        self.models = {name: Vectors.load(p) for name, p in
                       (("word2vec", ROOT / "models" / "sgns.npz"), ("PPMI + SVD", ROOT / "models" / "ppmi.npz"))
                       if p.exists()}
        self.names = list(self.models)
        self.model_i = 0
        self.text = ""
        self.points, self.side, self.arrows = [], [], []
        self.message = "type a word, or three for an analogy" if self.names else "no vectors: run python train.py"
        if self.names:
            self.query("king")

    @property
    def vec(self):
        return self.models[self.names[self.model_i]]

    def query(self, text):
        words = text.lower().split()
        unknown = [w for w in words if w not in self.vec]
        if not words or unknown:
            self.message = f"not in the 30,000-word vocabulary: {' '.join(unknown)}" if unknown else self.message
            return
        if len(words) == 3:
            self.analogy(*words)
        else:
            self.neighbourhood(words[0])

    def neighbourhood(self, word):
        near = self.vec.nearest(word, NEIGHBOURS)
        names = [word] + [w for w, _ in near]
        xy = project(self.vec.unit[[self.vec.index[w] for w in names]])
        self.points = [(names[0], xy[0], GOLD, 1.0)] + [(w, p, ACCENT, s) for (w, s), p in zip(near, xy[1:])]
        self.arrows = [(xy[0], p, s) for (_, s), p in zip(near, xy[1:])]
        self.side = [f"{w:<16}{s:5.2f}" for w, s in near[:16]]
        self.message = f"nearest words to '{word}'"

    def analogy(self, a, b, c):
        answers = self.vec.analogy(a, b, c, 5)
        d = answers[0][0]
        names = [a, b, c, d] + [w for w, _ in answers[1:]]
        xy = project(self.vec.unit[[self.vec.index[w] for w in names]])
        colours = [ACCENT, ACCENT, ACCENT, GOLD] + [MUTED] * (len(names) - 4)
        self.points = [(w, p, col, 1.0) for w, p, col in zip(names, xy, colours)]
        self.arrows = [(xy[0], xy[1], 1.0), (xy[2], xy[3], 1.0)]        # the same offset, twice
        self.side = [f"{a} : {b}", f"{c} : ?", ""] + [f"{w:<16}{s:5.2f}" for w, s in answers]
        self.message = f"{a} is to {b} as {c} is to {d}"

    def handle(self, e):
        if e.type != pygame.KEYDOWN:
            return
        if e.key == pygame.K_RETURN:
            self.query(self.text)
            self.text = ""
        elif e.key == pygame.K_BACKSPACE:
            self.text = self.text[:-1]
        elif e.key == pygame.K_TAB and len(self.names) > 1:
            self.model_i = (self.model_i + 1) % len(self.names)
            last = self.message.split("'")
            self.query(last[1] if len(last) > 2 else "king")
        elif e.unicode and (e.unicode.isalpha() or e.unicode == " ") and len(self.text) < 40:
            self.text += e.unicode.lower()

    def render(self):
        s = self.screen
        s.fill(BG)
        for p, q, w in self.arrows:
            pygame.draw.line(s, (40 + int(60 * w), 60 + int(80 * w), 110 + int(100 * w)),
                             (float(p[0]), float(p[1])), (float(q[0]), float(q[1])), 2)
        for word, p, colour, _ in self.points:
            x, y = float(p[0]), float(p[1])
            pygame.draw.circle(s, colour, (x, y), 5)
            s.blit(self.word_font.render(word, True, colour), (x + 8, y - 11))
        pygame.draw.rect(s, (16, 18, 28), (MAP, 0, PANEL, H))
        x0 = MAP + 20
        lines = [("WORD ATLAS", GOLD, self.big), (f"model   {self.names[self.model_i] if self.names else '-'}", None, None),
                 ("", None, None)] + [(t, None, None) for t in self.side] + \
                [("", None, None), ("enter   map a word", MUTED, None), ("        or 'man king woman'", MUTED, None),
                 ("tab     switch model", MUTED, None)]
        y = 20
        for text, colour, font in lines:
            f = font or self.font
            s.blit(f.render(text, True, colour or INK), (x0, y))
            y += f.get_height() + 5
        s.blit(self.font.render(self.message, True, (126, 232, 200)), (20, H - 70))
        pygame.draw.rect(s, (30, 34, 48), (20, H - 44, MAP - 40, 30), border_radius=6)
        s.blit(self.font.render("> " + self.text + "_", True, INK), (30, H - 38))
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
