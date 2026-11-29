"""Pygame window: watch noise turn into a shape, or draw your own shape and teach it."""
import threading
import time
from pathlib import Path

import numpy as np
import pygame
import torch

from .model import Denoiser, T, predict_eps_x0, schedule, train
from .shapes import SHAPES

ROOT = Path(__file__).resolve().parent.parent
SIZE, PANEL, N = 720, 320, 3000
SCALE = SIZE / 5.0                 # world [-2.5, 2.5] -> pixels
FAST_STEPS = 20                    # DDIM walk shown when fast mode is on


def to_px(p):
    return (p[:, 0] * SCALE + SIZE / 2, -p[:, 1] * SCALE + SIZE / 2)


def to_world(xy):
    return np.array([(xy[0] - SIZE / 2) / SCALE, -(xy[1] - SIZE / 2) / SCALE])


class App:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Tiny Diffusion — noise to shape")
        self.screen = pygame.display.set_mode((SIZE + PANEL, SIZE))
        self.font = pygame.font.SysFont("consolas", 17)
        self.models = {}
        for name in SHAPES:
            f = ROOT / "models" / f"{name}.pt"
            if f.exists():
                m = Denoiser()
                m.load_state_dict(torch.load(f))
                self.models[name] = m
        self.names = list(self.models)
        self.current = self.names[0] if self.names else None
        self.strokes, self.drawing = [], False
        self.status = "" if self.names else "no trained models: run python benchmark.py, or draw one"
        self.training = False
        self.fast = False
        self.betas, self.alphas, self.abar = schedule()
        self.restart()

    def restart(self):
        self.g = torch.Generator().manual_seed(int(np.random.default_rng().integers(1e9)))
        self.x = torch.randn(N, 2, generator=self.g)
        self.t = T - 1
        self.ddim_i = 0                                       # position in the DDIM walk (fast mode)
        self.ts = torch.linspace(T - 1, 0, FAST_STEPS).long()
        self.pause_frames = 0

    @torch.no_grad()
    def advance(self):
        if self.current is None or self.t < 0:
            self.pause_frames += 1
            if self.pause_frames > 120 and self.current is not None:
                self.restart()
            return
        m, t = self.models[self.current], self.t
        if self.fast:
            self.advance_ddim(m)
            return
        eps = m(self.x, torch.full((N,), t))
        mean = (self.x - self.betas[t] / (1 - self.abar[t]).sqrt() * eps) / self.alphas[t].sqrt()
        self.x = mean + (self.betas[t].sqrt() * torch.randn(N, 2, generator=self.g) if t > 0 else 0)
        self.t -= 1

    def advance_ddim(self, m):
        """One deterministic DDIM step: estimate the clean point, then jump to the next noise level."""
        i = self.ddim_i
        t = int(self.ts[i])
        eps, x0 = predict_eps_x0(m, self.x, t, self.abar)
        x0 = x0.clamp(-3, 3)
        a_next = self.abar[self.ts[i + 1]] if i + 1 < len(self.ts) else torch.tensor(1.0)
        self.x = a_next.sqrt() * x0 + (1 - a_next).sqrt() * eps
        self.ddim_i += 1
        self.t = int(self.ts[i + 1]) if i + 1 < len(self.ts) else -1
        self.pause_frames = -60 if self.t < 0 else 0          # hold the finished shape a little longer

    def save_snapshot(self):
        """Save the current window as snapshots/<shape>-t<step>-<time>.png."""
        folder = ROOT / "snapshots"
        folder.mkdir(exist_ok=True)
        name = (self.current or "empty").replace(" ", "-")
        path = folder / f"{name}-t{max(self.t + 1, 0):03d}-{time.strftime('%H%M%S')}.png"
        pygame.image.save(self.screen, str(path))
        self.status = f"saved {path.name}"

    def train_drawing(self):
        pts = []
        for s in self.strokes:
            s = np.array([to_world(p) for p in s])
            for a, b in zip(s, s[1:]):
                k = max(2, int(np.linalg.norm(b - a) * 60))
                pts.append(a + (b - a) * np.linspace(0, 1, k)[:, None])
        data = np.vstack(pts)
        data = (data + np.random.default_rng().normal(0, 0.03, data.shape)).astype(np.float32)
        self.training = True
        self.status = "training on your drawing..."

        def work():
            model, _ = train(data, iters=2000, log_every=400, log=lambda s: setattr(self, "status", s))
            self.models["your drawing"] = model
            if "your drawing" not in self.names:
                self.names.append("your drawing")
            self.current = "your drawing"
            self.strokes = []
            self.training = False
            self.status = "trained: watch it generate your shape"
            self.restart()

        threading.Thread(target=work, daemon=True).start()

    def run(self):
        clock = pygame.time.Clock()
        while True:
            clock.tick(40)
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    pygame.quit()
                    return
                self.handle(e)
            if not self.strokes and not self.training:
                self.advance()
            self.render()

    def handle(self, e):
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and e.pos[0] < SIZE and not self.training:
            self.strokes.append([e.pos])
            self.drawing = True
        elif e.type == pygame.MOUSEMOTION and self.drawing:
            self.strokes[-1].append(e.pos)
        elif e.type == pygame.MOUSEBUTTONUP and e.button == 1:
            self.drawing = False
        elif e.type == pygame.KEYDOWN:
            if pygame.K_1 <= e.key <= pygame.K_9 and e.key - pygame.K_1 < len(self.names):
                self.current = self.names[e.key - pygame.K_1]
                self.restart()
            elif e.key == pygame.K_SPACE:
                self.restart()
            elif e.key == pygame.K_RETURN and self.strokes and not self.training:
                self.train_drawing()
            elif e.key == pygame.K_c:
                self.strokes = []
            elif e.key == pygame.K_p:
                self.save_snapshot()
            elif e.key == pygame.K_d:
                self.fast = not self.fast
                self.status = f"fast mode: DDIM, {FAST_STEPS} steps" if self.fast else f"full mode: DDPM, {T} steps"
                self.restart()

    def render(self):
        s = self.screen
        s.fill((10, 12, 20))
        if self.strokes:
            for st in self.strokes:
                if len(st) > 1:
                    pygame.draw.lines(s, (255, 200, 120), False, st, 3)
        else:
            px, py = to_px(self.x.numpy())
            done = self.t < 0
            colour = (126, 232, 200) if done else (90, 176, 255)
            for x, y in zip(px.astype(int), py.astype(int)):
                if 0 <= x < SIZE and 0 <= y < SIZE:
                    s.set_at((x, y), colour)
                    s.set_at((x + 1, y), colour)
        x0 = SIZE + 18
        pygame.draw.rect(s, (16, 18, 26), (SIZE, 0, PANEL, SIZE))
        step = max(self.t + 1, 0)
        lines = [("TINY DIFFUSION", (255, 200, 120)), ("", None), (f"shape   {self.current}", None),
                 (f"step    t = {step:3d} / {T}" + ("  (DDIM)" if self.fast else ""), None)]
        bar = int((T - step) / T * (PANEL - 40))
        lines += [("", None)] * 2 + [(f"{i + 1}       {n}", None) for i, n in enumerate(self.names)] + \
                 [("space   generate again", None), ("", None), ("draw    drag on the left", None),
                  ("enter   learn the drawing (~10 s)", None), ("c       clear drawing", None),
                  (f"d       fast mode ({FAST_STEPS} DDIM steps)", None), ("p       save a screenshot", None), ("", None),
                  (self.status[:34], (126, 232, 200))]
        for i, (t, c) in enumerate(lines):
            s.blit(self.font.render(t, True, c or (180, 190, 210)), (x0, 20 + 22 * i))
        pygame.draw.rect(s, (40, 44, 60), (x0, 20 + 22 * 4 + 6, PANEL - 40, 10))
        pygame.draw.rect(s, (126, 232, 200), (x0, 20 + 22 * 4 + 6, bar, 10))
        pygame.display.flip()


def main():
    App().run()
