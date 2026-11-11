"""Pygame window: grow the picture from one cell, then cut holes in it and watch it heal."""
from pathlib import Path

import numpy as np
import pygame
import torch

from .model import CHANNELS, CellularAutomaton, damage_circle, hidden_image, seed, to_image
from .targets import SIZE, TARGETS

ROOT = Path(__file__).resolve().parent.parent
SCALE = 18
PANEL = 300


class App:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Regrow — cells that grow a picture and heal it")
        self.screen = pygame.display.set_mode((SIZE * SCALE + PANEL, SIZE * SCALE))
        self.font = pygame.font.SysFont("consolas", 17)
        self.clock = pygame.time.Clock()
        self.models = sorted(p.stem for p in (ROOT / "models").glob("*.pt"))
        if not self.models:
            raise SystemExit("No trained model in models/. Train one: python -m regrow.train flower")
        self.model_i = 0
        self.steps_per_frame = 1
        self.paused = False
        self.brush = 4
        self.view = -1          # -1 = the picture, 0..7 = a hidden channel
        self.load()

    def load(self):
        name = self.models[self.model_i]
        self.ca = CellularAutomaton()
        self.ca.load_state_dict(torch.load(ROOT / "models" / f"{name}.pt"))
        self.ca.eval()
        self.target = TARGETS[name]() if name in TARGETS else None
        self.reset()

    def reset(self):
        self.x = seed(1, SIZE)
        self.step = 0

    def run(self):
        while True:
            self.clock.tick(30)
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    pygame.quit()
                    return
                self.handle(e)
            buttons = pygame.mouse.get_pressed()
            mx, my = pygame.mouse.get_pos()
            if buttons[0] and mx < SIZE * SCALE:
                self.x = damage_circle(self.x, mx // SCALE, my // SCALE, self.brush)
            if not self.paused:
                with torch.no_grad():
                    self.x = self.ca(self.x, self.steps_per_frame)
                self.step += self.steps_per_frame
            self.render()

    def handle(self, e):
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 3 and e.pos[0] < SIZE * SCALE:
            cx, cy = e.pos[0] // SCALE, e.pos[1] // SCALE              # plant a new seed here
            self.x[:, 3:, cy, cx] = 1.0
        if e.type != pygame.KEYDOWN:
            return
        if e.key == pygame.K_r:
            self.reset()
        elif e.key == pygame.K_h:                                         # cut the picture in half
            self.x = self.x.clone()
            self.x[..., :, SIZE // 2:] = 0
        elif e.key == pygame.K_TAB and len(self.models) > 1:
            self.model_i = (self.model_i + 1) % len(self.models)
            self.load()
        elif e.key == pygame.K_UP:
            self.steps_per_frame = min(8, self.steps_per_frame * 2)
        elif e.key == pygame.K_DOWN:
            self.steps_per_frame = max(1, self.steps_per_frame // 2)
        elif e.key == pygame.K_v:
            self.view = (self.view + 2) % (CHANNELS - 3) - 1
        elif e.key == pygame.K_SPACE:
            self.paused = not self.paused
        elif e.key in (pygame.K_LEFTBRACKET, pygame.K_MINUS):
            self.brush = max(1, self.brush - 1)
        elif e.key in (pygame.K_RIGHTBRACKET, pygame.K_EQUALS):
            self.brush = min(10, self.brush + 1)

    def render(self):
        s = self.screen
        img = to_image(self.x) if self.view < 0 else hidden_image(self.x, self.view)
        surf = pygame.surfarray.make_surface(img.swapaxes(0, 1))
        s.blit(pygame.transform.scale(surf, (SIZE * SCALE, SIZE * SCALE)), (0, 0))
        mx, my = pygame.mouse.get_pos()
        if mx < SIZE * SCALE:
            pygame.draw.circle(s, (200, 60, 60), (mx, my), self.brush * SCALE, 1)
        x0 = SIZE * SCALE + 18
        pygame.draw.rect(s, (16, 18, 24), (SIZE * SCALE, 0, PANEL, SIZE * SCALE))
        alive = int((self.x[0, 3] > 0.1).sum())
        err = float(((self.x[0, :4].detach().clamp(0, 1).permute(1, 2, 0).numpy() - self.target) ** 2).mean()) if self.target is not None else 0
        lines = [("REGROW", (255, 200, 120)), ("", None), (f"picture   {self.models[self.model_i]}", None),
                 (f"step      {self.step}", None), (f"alive     {alive} cells", None), (f"error     {err:.4f}", None),
                 (f"speed     {self.steps_per_frame} steps/frame", None), (f"brush     {self.brush}", None),
                 (f"view      {'picture' if self.view < 0 else f'hidden channel {self.view + 1}/8'}", None), ("", None),
                 ("drag      cut cells away", None), ("right     plant a seed", None), ("h         cut it in half", None),
                 ("r         start from one cell", None), ("[ / ]     brush size", None), ("up/down   speed", None),
                 ("space     pause", None), ("v         view hidden channels", None), ("tab       next picture", None)]
        for i, (t, c) in enumerate(lines):
            s.blit(self.font.render(t, True, c or (180, 190, 210)), (x0, 20 + 22 * i))
        pygame.display.flip()


def main():
    App().run()
