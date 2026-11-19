"""Palette Thief window. Drop a photo on the left (the palette) and one on the right (to repaint).

    python -m palette
"""
import numpy as np
import pygame
from PIL import Image

from .core import palette, posterise, transfer
from .scenes import SCENES

PANE = 480, 320
W, H = PANE[0] * 3 + 40, PANE[1] + 190


def load(path):
    img = Image.open(path).convert("RGB")
    img.thumbnail((PANE[0] * 2, PANE[1] * 2))
    return np.asarray(img, float) / 255


def to_surface(img):
    small = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    small.thumbnail(PANE)
    a = np.asarray(small)
    return pygame.surfarray.make_surface(a.swapaxes(0, 1))


class App:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Palette Thief")
        self.screen = pygame.display.set_mode((W, H))
        self.font = pygame.font.SysFont("consolas", 17)
        names = list(SCENES)
        self.scene_i = 0
        self.source = SCENES[names[0]]()
        self.target = SCENES[names[1]]()
        self.k = 6
        self.mode = "transfer"
        self.recompute()

    def recompute(self):
        self.colours, self.share = palette(self.source, self.k)
        self.result = transfer(self.target, self.colours) if self.mode == "transfer" else posterise(self.target, self.colours)
        self.surfs = [to_surface(self.source), to_surface(self.target), to_surface(self.result)]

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

    def handle(self, e):
        if e.type == pygame.DROPFILE:
            x = pygame.mouse.get_pos()[0]
            try:
                img = load(e.file)
            except Exception:
                return
            if x < PANE[0] + 20:
                self.source = img
            else:
                self.target = img
            self.recompute()
        elif e.type == pygame.KEYDOWN:
            if e.key in (pygame.K_UP, pygame.K_EQUALS):
                self.k = min(16, self.k + 1)
            elif e.key in (pygame.K_DOWN, pygame.K_MINUS):
                self.k = max(2, self.k - 1)
            elif e.key == pygame.K_m:
                self.mode = "posterise" if self.mode == "transfer" else "transfer"
            elif e.key == pygame.K_x:
                self.source, self.target = self.target, self.source
            elif e.key == pygame.K_TAB:
                names = list(SCENES)
                self.scene_i = (self.scene_i + 1) % len(names)
                self.source = SCENES[names[self.scene_i]]()
                self.target = SCENES[names[(self.scene_i + 1) % len(names)]]()
            elif e.key == pygame.K_s:
                Image.fromarray((self.result * 255).astype(np.uint8)).save("palette_thief.png")
                return
            else:
                return
            self.recompute()

    def render(self):
        s = self.screen
        s.fill((16, 18, 24))
        labels = ["palette from (drop a photo here)", "repaint this (drop a photo here)",
                  "result: " + ("colour transfer" if self.mode == "transfer" else "posterised")]
        for i, (surf, label) in enumerate(zip(self.surfs, labels)):
            x = 10 + i * (PANE[0] + 10)
            s.blit(surf, (x, 36))
            s.blit(self.font.render(label, True, (180, 190, 210)), (x, 10))
        y = PANE[1] + 50
        x = 10
        for c, share in zip(self.colours, self.share):
            w = max(8, int(share * (PANE[0] * 3)))
            pygame.draw.rect(s, tuple(int(v * 255) for v in c), (x, y, w, 50))
            x += w
        s.blit(self.font.render(f"{self.k} colours, sized by how much of the picture they cover", True, (180, 190, 210)), (10, y + 58))
        help_ = "up/down colours   m transfer/posterise   x swap   tab next demo scenes   s save result"
        s.blit(self.font.render(help_, True, (120, 130, 150)), (10, H - 30))
        pygame.display.flip()


App().run()
