"""Pygame window: draw a shape, then watch the circles redraw it."""
import numpy as np
import pygame

from . import fourier
from .shapes import SHAPES

W, H = 1100, 760
BG = (12, 14, 22)
CIRCLE = (70, 90, 130)
ARM = (150, 170, 210)
INK = (255, 190, 90)
GHOST = (60, 64, 80)
SAMPLES = 512
COUNTS = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, SAMPLES]


class App:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Epicycle — draw anything")
        self.screen = pygame.display.set_mode((W, H))
        self.font = pygame.font.SysFont("consolas", 18)
        self.clock = pygame.time.Clock()
        self.shape_names = list(SHAPES)
        self.shape_i = 0
        self.count_i = 8
        self.speed = 1.0
        self.show_circles = True
        self.drawing = []
        self.load(SHAPES[self.shape_names[0]](), scale=520)

    # --- path handling -------------------------------------------------
    def load(self, points, scale=1.0):
        pts = np.asarray(points, float) * scale
        pts -= pts.mean(axis=0)
        self.path = fourier.resample(pts, SAMPLES)
        self.all_circles = fourier.circles(self.path)
        self.set_count(self.count_i)

    def set_count(self, i):
        self.count_i = max(0, min(len(COUNTS) - 1, i))
        self.chain = self.all_circles[:COUNTS[self.count_i]]
        self.err = fourier.error(self.path, self.chain)
        self.energy = fourier.energy_kept(self.path, self.chain)
        self.trace = []
        self.t = 0.0

    # --- loop ----------------------------------------------------------
    def run(self):
        while True:
            dt = self.clock.tick(60) / 1000
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    pygame.quit()
                    return
                self.handle(e)
            if not self.drawing:
                self.t += dt * self.speed / 8
                if self.t >= 1.0:
                    self.t -= 1.0
                    self.trace = []
            self.render()

    def handle(self, e):
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
            self.drawing = [e.pos]
        elif e.type == pygame.MOUSEMOTION and self.drawing:
            if np.hypot(e.pos[0] - self.drawing[-1][0], e.pos[1] - self.drawing[-1][1]) > 2:
                self.drawing.append(e.pos)
        elif e.type == pygame.MOUSEBUTTONUP and e.button == 1 and self.drawing:
            if len(self.drawing) > 8:
                self.load(self.drawing)
            self.drawing = []
        elif e.type == pygame.KEYDOWN:
            if e.key in (pygame.K_UP, pygame.K_EQUALS):
                self.set_count(self.count_i + 1)
            elif e.key in (pygame.K_DOWN, pygame.K_MINUS):
                self.set_count(self.count_i - 1)
            elif e.key == pygame.K_RIGHT:
                self.speed = min(8.0, self.speed * 1.5)
            elif e.key == pygame.K_LEFT:
                self.speed = max(0.1, self.speed / 1.5)
            elif e.key == pygame.K_s:
                self.save_svg()
            elif e.key == pygame.K_c:
                self.show_circles = not self.show_circles
            elif e.key == pygame.K_TAB:
                self.shape_i = (self.shape_i + 1) % len(self.shape_names)
                self.load(SHAPES[self.shape_names[self.shape_i]](), scale=520)

    def save_svg(self):
        from pathlib import Path
        out = Path("exports")
        out.mkdir(exist_ok=True)
        path = out / f"epicycle-{len(self.chain)}-circles-{len(list(out.glob('*.svg'))) + 1:03d}.svg"
        path.write_text(fourier.to_svg(self.chain), encoding="utf-8")
        self.saved = f"saved {path.as_posix()}"

    def render(self):
        s = self.screen
        s.fill(BG)
        cx, cy = W // 2 + 120, H // 2
        off = np.array([cx, cy])
        if self.drawing:
            if len(self.drawing) > 1:
                pygame.draw.lines(s, INK, False, self.drawing, 2)
        else:
            pygame.draw.lines(s, GHOST, True, (self.path + off).tolist(), 1)
            pts = fourier.tips(self.chain, self.t)
            xy = np.column_stack([pts.real, pts.imag]) + off
            if self.show_circles:
                for c, centre in zip(self.chain, xy[:-1]):
                    if c.radius > 1:
                        pygame.draw.circle(s, CIRCLE, centre, c.radius, 1)
                pygame.draw.lines(s, ARM, False, xy.tolist(), 1)
            self.trace.append(tuple(xy[-1]))
            if len(self.trace) > 1:
                pygame.draw.lines(s, INK, False, self.trace, 3)
            pygame.draw.circle(s, INK, xy[-1], 4)
        lines = [
            "EPICYCLE",
            f"circles   {len(self.chain)} / {len(self.all_circles)}",
            f"error     {self.err:.1f} px",
            f"energy    {self.energy * 100:.2f}%",
            f"speed     {self.speed:.1f}x",
            "",
            "drag      draw a closed shape",
            "up/down   more / fewer circles",
            "left/rt   slower / faster",
            "tab       next built-in shape",
            "c         show / hide circles",
            "s         save the drawing as SVG",
        ]
        if getattr(self, "saved", ""):
            lines += ["", self.saved]
        for i, line in enumerate(lines):
            s.blit(self.font.render(line, True, INK if i == 0 else ARM), (24, 24 + 24 * i))
        pygame.display.flip()


def main():
    App().run()
