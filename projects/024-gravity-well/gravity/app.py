"""Pygame sandbox: fling planets around a star, or watch the discovered three-body orbit."""
import json
from pathlib import Path

import numpy as np
import pygame

from .physics import energy, step
from .search import initial_state

ROOT = Path(__file__).resolve().parent.parent
W, H, PANEL = 1000, 760, 300
SCALE = 260                       # pixels per unit
COLOURS = [(255, 190, 90), (126, 232, 200), (255, 122, 154), (90, 176, 255), (190, 140, 255), (240, 230, 110)]


def to_screen(p):
    return W / 2 + p[0] * SCALE, H / 2 + p[1] * SCALE


def to_world(xy):
    return np.array([(xy[0] - W / 2) / SCALE, (xy[1] - H / 2) / SCALE])


class App:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Gravity Well")
        self.screen = pygame.display.set_mode((W + PANEL, H))
        self.font = pygame.font.SysFont("consolas", 17)
        self.trails = pygame.Surface((W, H))
        self.drag = None
        self.speed = 4
        self.load_orbit()

    def load_orbit(self):
        f = ROOT / "orbits" / "found.json"
        if f.exists():
            o = json.loads(f.read_text())[0]
            pos, vel = initial_state(o["x"], o["vx"], o["vy"])
        else:                                                   # the published figure-eight
            pos = np.array([[-0.97000436, 0.24308753], [0.97000436, -0.24308753], [0, 0]])
            vel = np.array([[0.466203685, 0.43236573], [0.466203685, 0.43236573], [-0.93240737, -0.86473146]])
        self.set_bodies(pos, vel, np.ones(3), "three-body figure-eight")

    def sun(self):
        self.set_bodies(np.zeros((1, 2)), np.zeros((1, 2)), np.array([20.0]), "sandbox: drag to launch planets")

    def set_bodies(self, pos, vel, mass, title):
        self.pos, self.vel, self.mass = pos.astype(float), vel.astype(float), mass.astype(float)
        self.title = title
        self.e0 = energy(self.pos, self.vel, self.mass)
        self.t = 0.0
        self.trails.fill((8, 10, 18))

    def run(self):
        clock = pygame.time.Clock()
        while True:
            clock.tick(60)
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    pygame.quit()
                    return
                self.handle(e)
            for _ in range(self.speed):
                self.pos, self.vel = step(self.pos, self.vel, self.mass, 0.002)
                self.t += 0.002
            far = np.linalg.norm(self.pos, axis=1) > 8                    # lost to deep space
            if far.any() and len(self.mass) > 1:
                keep = ~far
                self.pos, self.vel, self.mass = self.pos[keep], self.vel[keep], self.mass[keep]
            self.render()

    def handle(self, e):
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and e.pos[0] < W:
            self.drag = e.pos
        elif e.type == pygame.MOUSEBUTTONUP and e.button == 1 and self.drag:
            start = to_world(self.drag)
            v = (to_world(e.pos) - start) * 3
            self.pos = np.vstack([self.pos, start])
            self.vel = np.vstack([self.vel, v])
            self.mass = np.append(self.mass, 0.05)
            self.e0 = energy(self.pos, self.vel, self.mass)
            self.drag = None
        elif e.type == pygame.KEYDOWN:
            if e.key == pygame.K_8:
                self.load_orbit()
            elif e.key == pygame.K_s:
                self.sun()
            elif e.key == pygame.K_k:                                      # kick: test stability
                self.vel = self.vel + np.random.default_rng().normal(0, 0.01, self.vel.shape)
            elif e.key == pygame.K_c:
                self.trails.fill((8, 10, 18))
            elif e.key == pygame.K_UP:
                self.speed = min(64, self.speed * 2)
            elif e.key == pygame.K_DOWN:
                self.speed = max(1, self.speed // 2)

    def render(self):
        s = self.screen
        self.trails.fill((8, 10, 18), special_flags=pygame.BLEND_RGB_MAX)
        for i, p in enumerate(self.pos):
            pygame.draw.circle(self.trails, [c // 3 for c in COLOURS[i % len(COLOURS)]], to_screen(p), 2)
        s.blit(self.trails, (0, 0))
        for i, (p, m) in enumerate(zip(self.pos, self.mass)):
            pygame.draw.circle(s, COLOURS[i % len(COLOURS)], to_screen(p), max(4, int(6 * m ** (1 / 3))))
        if self.drag:
            pygame.draw.line(s, (200, 200, 220), self.drag, pygame.mouse.get_pos(), 1)
        x0 = W + 18
        pygame.draw.rect(s, (14, 16, 24), (W, 0, PANEL, H))
        drift = abs((energy(self.pos, self.vel, self.mass) - self.e0) / self.e0) if self.e0 else 0
        lines = [("GRAVITY WELL", (255, 200, 120)), ("", None), (self.title[:30], None), (self.title[30:], None),
                 (f"bodies   {len(self.mass)}", None), (f"time     {self.t:.1f}", None),
                 (f"energy drift {drift:.1e}", None), (f"speed    {self.speed}x", None), ("", None),
                 ("8     figure-eight orbit", None), ("s     sun sandbox", None), ("drag  launch a planet", None),
                 ("k     kick everything", None), ("c     clear trails", None), ("up/dn speed", None)]
        for i, (t, c) in enumerate(lines):
            s.blit(self.font.render(t, True, c or (180, 190, 210)), (x0, 20 + 22 * i))
        pygame.display.flip()


def main():
    App().run()
