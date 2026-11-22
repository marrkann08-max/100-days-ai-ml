"""Pygame window: a Lenia world you can drop discovered creatures into."""
from pathlib import Path

import numpy as np
import pygame

from .colours import colourise
from .world import Rule, World

ROOT = Path(__file__).resolve().parent.parent
GRID, SCALE, PANEL = 192, 4, 300


def load_creatures():
    out = []
    for f in sorted((ROOT / "creatures").glob("*.npz")):
        d = np.load(f)
        rule = Rule(radius=int(d["radius"]), mu=float(d["mu"]), sigma=float(d["sigma"]), dt=float(d["dt"]),
                    rings=tuple(float(r) for r in d["rings"]))
        out.append((f.stem.replace("_", " "), rule, d["patch"]))
    return out


class App:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Lenia — creatures found by evolution")
        self.screen = pygame.display.set_mode((GRID * SCALE + PANEL, GRID * SCALE))
        self.font = pygame.font.SysFont("consolas", 17)
        self.creatures = load_creatures()
        if not self.creatures:
            raise SystemExit("No creatures yet: run  python discover.py  first.")
        self.i = 0
        self.speed = 2
        self.paused = False
        self.select(0)

    def select(self, i):
        self.i = i % len(self.creatures)
        _, rule, patch = self.creatures[self.i]
        self.world = World(rule, GRID)
        self.world.place(patch)
        self.steps = 0

    def run(self):
        clock = pygame.time.Clock()
        while True:
            clock.tick(60)
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    pygame.quit()
                    return
                self.handle(e)
            if not self.paused:
                self.world.step(self.speed)
                self.steps += self.speed
            self.render()

    def handle(self, e):
        if e.type == pygame.MOUSEBUTTONDOWN and e.pos[0] < GRID * SCALE:
            x, y = e.pos[0] // SCALE, e.pos[1] // SCALE
            if e.button == 1:                                  # drop another copy here
                patch = self.creatures[self.i][2]
                k = int(np.random.default_rng().integers(4))
                self.world.place(np.rot90(patch, k), x, y)
            elif e.button == 3:                                # wipe an area
                yy, xx = np.ogrid[:GRID, :GRID]
                self.world.a[(xx - x) ** 2 + (yy - y) ** 2 < 15 ** 2] = 0
        elif e.type == pygame.KEYDOWN:
            if e.key == pygame.K_RIGHT:
                self.select(self.i + 1)
            elif e.key == pygame.K_LEFT:
                self.select(self.i - 1)
            elif e.key == pygame.K_c:
                self.world.a[:] = 0
            elif e.key == pygame.K_r:
                self.world.a = np.random.default_rng().random((GRID, GRID)) * (np.random.default_rng().random((GRID, GRID)) < 0.1)
            elif e.key == pygame.K_UP:
                self.speed = min(16, self.speed * 2)
            elif e.key == pygame.K_DOWN:
                self.speed = max(1, self.speed // 2)
            elif e.key == pygame.K_SPACE:
                self.paused = not self.paused

    def render(self):
        s = self.screen
        surf = pygame.surfarray.make_surface(colourise(self.world.a).swapaxes(0, 1))
        s.blit(pygame.transform.smoothscale(surf, (GRID * SCALE, GRID * SCALE)), (0, 0))
        x0 = GRID * SCALE + 18
        pygame.draw.rect(s, (12, 14, 22), (GRID * SCALE, 0, PANEL, GRID * SCALE))
        name, rule, _ = self.creatures[self.i]
        lines = [("LENIA", (255, 220, 150)), ("", None), (f"{name}  ({self.i + 1}/{len(self.creatures)})", None),
                 (f"mu      {rule.mu:.4f}", None), (f"sigma   {rule.sigma:.4f}", None),
                 (f"rings   {', '.join(f'{r:.2f}' for r in rule.rings)}", None), (f"radius  {rule.radius}", None),
                 ("", None), (f"step    {self.steps}", None), (f"mass    {self.world.mass():.0f}", None),
                 (f"speed   {self.speed}x", None), ("", None),
                 ("left/right  creature", None), ("click       drop a copy", None), ("right-click wipe an area", None),
                 ("r           random soup", None), ("c           clear", None), ("up/down     speed", None),
                 ("space       pause", None)]
        for i, (t, c) in enumerate(lines):
            s.blit(self.font.render(t, True, c or (170, 190, 210)), (x0, 20 + 22 * i))
        pygame.display.flip()


def main():
    App().run()
