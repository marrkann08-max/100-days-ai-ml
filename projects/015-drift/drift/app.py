"""Pygame window: watch each generation race, draw your own track, test the champion."""
import numpy as np
import pygame

from .evolve import RAY_LEN, RAYS, Evolution, Race, sense
from .track import H, W, Track, random_track

PANEL = 300


class App:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Drift — cars that learn to drive")
        self.screen = pygame.display.set_mode((W + PANEL, H))
        self.font = pygame.font.SysFont("consolas", 17)
        self.clock = pygame.time.Clock()
        self.track_seed = 0
        self.set_track(Track(random_track(0)))
        self.evo = Evolution(seed=0)
        self.race = Race(self.track, self.evo.genomes)
        self.mode = "evolve"          # or "champion" (only the best car, on whatever track is shown)
        self.drawing = None
        self.speed = 2
        self.show_rays = True
        self.message = ""

    def set_track(self, track):
        self.track = track
        surf = pygame.Surface((W, H))
        surf.fill((22, 26, 20))
        road = np.zeros((W, H, 3), np.uint8)
        road[track.road.T] = (58, 60, 68)
        surf = pygame.surfarray.make_surface(road)
        surf.set_colorkey((0, 0, 0))
        self.bg = pygame.Surface((W, H))
        self.bg.fill((24, 30, 24))
        self.bg.blit(surf, (0, 0))
        pygame.draw.lines(self.bg, (80, 84, 92), True, track.centre.tolist(), 1)
        s, h = track.start, track.start_heading
        n = np.array([-np.sin(h), np.cos(h)]) * track.width / 2
        pygame.draw.line(self.bg, (240, 240, 240), s - n, s + n, 3)

    def restart_race(self):
        genomes = self.evo.genomes if self.mode == "evolve" else self.evo.champion[None]
        self.race = Race(self.track, genomes)

    def run(self):
        while True:
            self.clock.tick(60)
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    pygame.quit()
                    return
                self.handle(e)
            if self.drawing is None:
                for _ in range(self.speed):
                    if not self.race.step():
                        if self.mode == "evolve":
                            self.evo.next_generation(self.race.fitness())
                        self.restart_race()
                        break
            self.render()

    def handle(self, e):
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and e.pos[0] < W:
            self.drawing = [e.pos]
        elif e.type == pygame.MOUSEMOTION and self.drawing is not None:
            if np.hypot(*np.subtract(e.pos, self.drawing[-1])) > 6:
                self.drawing.append(e.pos)
        elif e.type == pygame.MOUSEBUTTONUP and e.button == 1 and self.drawing is not None:
            if len(self.drawing) > 20:
                self.set_track(Track(np.array(self.drawing, float)))
                self.restart_race()
            self.drawing = None
        elif e.type == pygame.KEYDOWN:
            if e.key == pygame.K_n:
                self.track_seed += 1
                self.set_track(Track(random_track(self.track_seed)))
                self.restart_race()
            elif e.key == pygame.K_c:
                self.mode = "champion" if self.mode == "evolve" else "evolve"
                self.restart_race()
            elif e.key == pygame.K_UP:
                self.speed = min(30, self.speed * 2)
            elif e.key == pygame.K_DOWN:
                self.speed = max(1, self.speed // 2)
            elif e.key == pygame.K_r:
                self.show_rays = not self.show_rays
            elif e.key == pygame.K_s:                     # keep the best driver
                from pathlib import Path
                from .evolve import save_champion
                Path("champions").mkdir(exist_ok=True)
                path = Path("champions") / f"gen{self.evo.generation:03d}.npz"
                save_champion(path, self.evo.champion, self.evo.generation)
                self.message = f"saved {path.as_posix()}"
            elif e.key == pygame.K_l:                     # race the newest saved driver here
                from pathlib import Path
                from .evolve import load_champion
                saved = sorted(Path("champions").glob("*.npz"))
                if saved:
                    self.evo.champion, gen = load_champion(saved[-1])
                    self.mode = "champion"
                    self.restart_race()
                    self.message = f"loaded {saved[-1].name} (gen {gen})"
                else:
                    self.message = "nothing saved yet: press S"
            elif e.key == pygame.K_f:                     # fast-forward 10 generations off screen
                self.evo.train([self.track], 10)
                self.restart_race()

    def render(self):
        s = self.screen
        s.blit(self.bg, (0, 0))
        if self.drawing and len(self.drawing) > 1:
            pygame.draw.lines(s, (255, 200, 120), False, self.drawing, 4)
        r = self.race
        lead = int(np.argmax(np.where(r.alive, r.progress, -1e9))) if r.alive.any() else int(np.argmax(r.progress))
        for i in range(len(r.pos)):
            colour = (255, 200, 90) if i == lead else ((120, 200, 255) if r.alive[i] else (90, 60, 60))
            self.car(r.pos[i], r.heading[i], colour)
        if self.show_rays and r.alive[lead]:
            d = sense(self.track, r.pos[lead:lead + 1], r.heading[lead:lead + 1])[0]
            for ang, dist in zip(RAYS, d):
                a = r.heading[lead] + ang
                end = r.pos[lead] + np.array([np.cos(a), np.sin(a)]) * dist * RAY_LEN
                pygame.draw.line(s, (255, 120, 120), r.pos[lead], end, 1)
                pygame.draw.circle(s, (255, 120, 120), end, 3)
        self.panel(W + 18)
        pygame.display.flip()

    def car(self, pos, heading, colour):
        c, si = np.cos(heading), np.sin(heading)
        pts = [(10, 0), (-7, 5), (-7, -5)]
        pygame.draw.polygon(self.screen, colour, [(pos[0] + x * c - y * si, pos[1] + x * si + y * c) for x, y in pts])

    def panel(self, x):
        s, e, r = self.screen, self.evo, self.race
        pygame.draw.rect(s, (16, 18, 24), (W, 0, PANEL, H))
        n = len(self.track.centre)
        lines = [("DRIFT", (255, 200, 120)), ("", None),
                 (f"mode        {'evolving 60 cars' if self.mode == 'evolve' else 'champion only'}", None),
                 (f"generation  {e.generation}", None),
                 (f"alive       {r.alive.sum()} / {len(r.alive)}", None),
                 (f"leader      {r.progress.max() / n:.2f} laps", None),
                 (f"best ever   {max(e.best_history, default=0):.2f}", None),
                 (f"speed       {self.speed}x", None), ("", None),
                 ("drag    draw a new track", None), ("n       random track", None),
                 ("c       champion / evolve", None), ("f       +10 generations", None),
                 ("up/down speed", None), ("r       rays on/off", None),
                 ("s / l   save / load champion", None), ("", None), (self.message, (140, 220, 160))]
        for i, (t, col) in enumerate(lines):
            s.blit(self.font.render(t, True, col or (180, 190, 210)), (x, 20 + 22 * i))
        y0, w, h = 20 + 22 * len(lines) + 10, PANEL - 40, 110
        pygame.draw.rect(s, (26, 28, 38), (x, y0, w, h))
        hist = e.best_history[-80:]
        if len(hist) > 1:
            top = max(max(hist), 1e-6)
            for series, col in ((e.mean_history[-80:], (120, 200, 255)), (hist, (255, 200, 90))):
                pts = [(x + i * w / (len(series) - 1), y0 + h - h * max(v, 0) / top) for i, v in enumerate(series)]
                pygame.draw.lines(s, col, False, pts, 2)
        s.blit(self.font.render("score: best / mean", True, (120, 130, 150)), (x, y0 + h + 4))


def main():
    App().run()
