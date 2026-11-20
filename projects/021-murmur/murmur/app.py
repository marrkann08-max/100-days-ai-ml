"""Murmur window: watch a flock dodge the hawk, switch rule sets, or be the hawk yourself.

    python -m murmur
"""
import json
from pathlib import Path

import numpy as np
import pygame

from .flock import CLASSIC, GENES, LONERS, WORLD, World

ROOT = Path(__file__).resolve().parent.parent
SIZE = int(WORLD)
PANEL = 300


def rule_sets():
    sets = {"solo runners": LONERS, "classic boids": CLASSIC,
            "hand-tuned + flee": np.array([1.0, 1.0, 1.5, 5.0, 0.2, 90.0])}
    evolved = ROOT / "results" / "evolved.json"
    if evolved.exists():
        g = json.loads(evolved.read_text())
        sets["evolved"] = np.array([g[k] for k in GENES])
    return sets


class App:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Murmur — flocks against a hawk")
        self.screen = pygame.display.set_mode((SIZE + PANEL, SIZE))
        self.font = pygame.font.SysFont("consolas", 17)
        self.sets = rule_sets()
        self.names = list(self.sets)
        self.i = len(self.names) - 1
        self.player_hawk = False
        self.trails = pygame.Surface((SIZE, SIZE), pygame.SRCALPHA)
        self.reset()

    def reset(self):
        self.world = World(self.sets[self.names[self.i]].copy(), birds=150, seed=int(np.random.default_rng().integers(1e6)))

    def run(self):
        clock = pygame.time.Clock()
        while True:
            clock.tick(60)
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    pygame.quit()
                    return
                if e.type == pygame.KEYDOWN:
                    self.key(e.key)
            target = pygame.mouse.get_pos() if self.player_hawk else None
            self.world.step(target)
            self.render()

    def key(self, k):
        if pygame.K_1 <= k <= pygame.K_9 and k - pygame.K_1 < len(self.names):
            self.i = k - pygame.K_1
            self.reset()
        elif k == pygame.K_r:
            self.reset()
        elif k == pygame.K_h:
            self.player_hawk = not self.player_hawk

    def render(self):
        s, w = self.screen, self.world
        self.trails.fill((10, 12, 20, 60), special_flags=pygame.BLEND_RGBA_MULT)
        s.fill((10, 12, 20))
        for p, v in zip(w.pos[w.alive], w.vel[w.alive]):
            tip = p + v * 2.2
            pygame.draw.line(s, (220, 230, 245), p, tip, 2)
        hx, hy = w.hawk
        pygame.draw.circle(s, (255, 90, 70), (int(hx), int(hy)), 8)
        pygame.draw.circle(s, (255, 90, 70), (int(hx), int(hy)), int(w.genome[5] * 1.5), 1)
        x0 = SIZE + 18
        pygame.draw.rect(s, (16, 18, 26), (SIZE, 0, PANEL, SIZE))
        g = w.genome
        lines = [("MURMUR", (255, 200, 120)), ("", None), (f"rules     {self.names[self.i]}", None),
                 (f"alive     {w.alive.sum()} / {len(w.alive)}", None), (f"caught    {w.caught}", None),
                 (f"time      {w.steps}", None), (f"hawk      {'YOU (mouse)' if self.player_hawk else 'chases nearest'}", None),
                 ("", None)] + [(f"{name:<11}{val:6.2f}", (150, 170, 200)) for name, val in zip(GENES, g)] + \
                [("", None)] + [(f"{i + 1}         {n}", None) for i, n in enumerate(self.names)] + \
                [("r         new hunt", None), ("h         be the hawk", None)]
        for i, (t, c) in enumerate(lines):
            s.blit(self.font.render(t, True, c or (180, 190, 210)), (x0, 20 + 22 * i))
        pygame.display.flip()


def main():
    App().run()
