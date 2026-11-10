"""Pygame window: paint ink into the dish, switch recipes, or drop in a photo to match."""
import threading

import numpy as np
import pygame

from .chemistry import PALETTES, RECIPES, Dish, Recipe, blobs, colourise
from .search import find_recipe, load_image

GRID, SCALE, PANEL = 256, 3, 320


class App:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Inkwell — reaction-diffusion painter")
        self.screen = pygame.display.set_mode((GRID * SCALE + PANEL, GRID * SCALE))
        self.font = pygame.font.SysFont("consolas", 17)
        self.clock = pygame.time.Clock()
        self.palettes = list(PALETTES)
        self.palette_i = 0
        self.speed = 12
        self.paused = False
        self.dish = Dish(GRID, RECIPES[0])
        self.target = None          # thumbnail surface of a dropped photo
        self.search_log = []
        self.searching = False
        self.found = None
        for x, y in [(128, 128), (90, 160), (170, 90)]:
            self.dish.drop(x, y)

    def run(self):
        while True:
            self.clock.tick(60)
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    pygame.quit()
                    return
                self.handle(e)
            if self.found is not None:               # a search finished in the background
                self.use_recipe(self.found)
                self.found = None
            buttons = pygame.mouse.get_pressed()
            mx, my = pygame.mouse.get_pos()
            if mx < GRID * SCALE:
                if buttons[0]:
                    self.dish.drop(mx // SCALE, my // SCALE, radius=4)
                elif buttons[2]:
                    self.dish.erase(mx // SCALE, my // SCALE)
            if not self.paused:
                self.dish.step(self.speed)
            self.render()

    def use_recipe(self, recipe):
        self.dish.recipe = recipe
        self.dish.clear()
        rng = np.random.default_rng()
        for _ in range(30):
            self.dish.drop(*rng.integers(0, GRID, 2), radius=int(rng.integers(3, 7)))

    # --- photo matching -------------------------------------------------
    def match(self, path):
        if self.searching:
            return
        try:
            img = load_image(path)
        except Exception as error:
            self.search_log = [f"can't open image: {error}"[:34]]
            return
        thumb = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        surf = pygame.surfarray.make_surface(np.repeat(thumb.T[:, :, None], 3, axis=2))
        self.target = pygame.transform.smoothscale(surf, (120, 120))
        self.search_log = ["searching..."]
        self.searching = True

        def work():
            res = find_recipe(img, generations=8, population=16,
                              log=lambda line: self.search_log.append(line[:34]))
            self.search_log.append(f"found F={res.feed:.4f} k={res.kill:.4f}")
            self.found = Recipe("photo match", res.feed, res.kill, "the chemistry closest to your photo")
            self.searching = False

        threading.Thread(target=work, daemon=True).start()

    def handle(self, e):
        if e.type == pygame.DROPFILE:
            self.match(e.file)
            return
        if e.type != pygame.KEYDOWN:
            return
        if pygame.K_1 <= e.key <= pygame.K_6:
            self.dish.recipe = RECIPES[e.key - pygame.K_1]
        elif e.key == pygame.K_p:
            self.palette_i = (self.palette_i + 1) % len(self.palettes)
        elif e.key == pygame.K_c:
            self.dish.clear()
        elif e.key == pygame.K_r:
            rng = np.random.default_rng()
            for _ in range(12):
                self.dish.drop(*rng.integers(0, GRID, 2), radius=int(rng.integers(3, 8)))
        elif e.key == pygame.K_SPACE:
            self.paused = not self.paused
        elif e.key == pygame.K_UP:
            self.speed = min(40, self.speed + 4)
        elif e.key == pygame.K_DOWN:
            self.speed = max(1, self.speed - 4)
        elif e.key == pygame.K_s:
            self.save()

    def save(self):
        """Save the dish twice: as it is, and tiled 2 x 2 (the edges wrap, so the tiles join seamlessly)."""
        from pathlib import Path
        from PIL import Image
        out = Path("exports")
        out.mkdir(exist_ok=True)
        n = len(list(out.glob("inkwell-*-tile.png"))) + 1
        rgb = colourise(self.dish.v, self.palettes[self.palette_i])
        name = f"inkwell-{n:03d}-{self.dish.recipe.name.replace(' ', '-')}"
        Image.fromarray(rgb).resize((GRID * SCALE, GRID * SCALE), Image.NEAREST).save(out / f"{name}.png")
        Image.fromarray(np.tile(rgb, (2, 2, 1))).save(out / f"{name}-tile.png")
        self.search_log = ["saved to exports/", name[:34]]

    def readout(self):
        """Ink coverage and patch count, refreshed twice a second (counting every frame is slow)."""
        now = pygame.time.get_ticks()
        if now - getattr(self, "_read_at", -10_000) > 500:
            self._read_at = now
            n, cover = blobs(self.dish.v)
            self._read = f"ink     {cover * 100:4.1f}%  {n} patches"
        return self._read

    def render(self):
        rgb = colourise(self.dish.v, self.palettes[self.palette_i])
        surf = pygame.surfarray.make_surface(rgb.swapaxes(0, 1))
        self.screen.blit(pygame.transform.scale(surf, (GRID * SCALE, GRID * SCALE)), (0, 0))
        x0 = GRID * SCALE
        pygame.draw.rect(self.screen, (16, 16, 22), (x0, 0, PANEL, GRID * SCALE))
        r = self.dish.recipe
        lines = ["INKWELL", "", f"recipe  {r.name}", f"  feed {r.feed:.4f}  kill {r.kill:.4f}",
                 f"palette {self.palettes[self.palette_i]}", f"speed   {self.speed} steps/frame", self.readout(),
                 "paused" if self.paused else "", "",
                 "left drag   paint ink", "right drag  erase", "1-6         recipe", "p           palette",
                 "r           random drops", "c           clear dish", "up/down     speed",
                 "space       pause", "s           save image", "", "drop a photo here to find",
                 "the chemistry that grows it"]
        for i, line in enumerate(lines):
            colour = (255, 200, 120) if i == 0 else (180, 190, 210)
            self.screen.blit(self.font.render(line, True, colour), (x0 + 18, 20 + 22 * i))
        y = 20 + 22 * len(lines) + 10
        if self.target is not None:
            self.screen.blit(self.target, (x0 + 18, y))
            y += 130
        for line in self.search_log[-6:]:
            self.screen.blit(self.font.render(line, True, (140, 220, 190)), (x0 + 18, y))
            y += 20
        pygame.display.flip()


def main():
    App().run()
