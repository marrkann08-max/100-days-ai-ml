"""Pygame window: five strategies serve the same headlines side by side, live."""
import math

import numpy as np
import pygame

from .strategies import STRATEGIES, Thompson, World, headlines

W, H = 1240, 760
COLOURS = [(138, 147, 166), (90, 176, 255), (255, 190, 90), (126, 232, 200), (255, 122, 154)]
ARM_COLOURS = [(255, 120, 120), (255, 190, 90), (240, 230, 110), (126, 232, 160), (90, 176, 255), (190, 140, 255)]
TITLES = ["Local cat elected mayor", "10 bugs only seniors find", "Why your tea tastes flat",
          "The quiet rise of trams", "We tried 40 keyboards", "A map of every bakery"]


def beta_pdf(x, a, b):
    log = (a - 1) * np.log(x) + (b - 1) * np.log1p(-x) + math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    return np.exp(log)


class App:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Bandit Lab — explore or exploit?")
        self.screen = pygame.display.set_mode((W, H))
        self.font = pygame.font.SysFont("consolas", 16)
        self.big = pygame.font.SysFont("consolas", 20, bold=True)
        self.clock = pygame.time.Clock()
        self.seed = 0
        self.drift = 0.0
        self.speed = 5
        self.paused = False
        self.reset()

    def reset(self, new_rates=False):
        if new_rates:
            self.seed += 1
        rng = np.random.default_rng(self.seed)
        self.world = World(headlines(rng), np.random.default_rng(self.seed + 1), self.drift)
        self.players = [cls(len(self.world.rates), np.random.default_rng(self.seed + 2 + i)) for i, cls in enumerate(STRATEGIES)]
        self.regret = [[0.0] for _ in self.players]
        self.visitors = 0

    def step(self):
        for p, r in zip(self.players, self.regret):
            arm = p.choose()
            p.update(arm, self.world.pull(arm))
            r.append(r[-1] + self.world.rates.max() - self.world.rates[arm])
        self.world.tick()
        self.visitors += 1

    def run(self):
        while True:
            self.clock.tick(60)
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    pygame.quit()
                    return
                if e.type == pygame.KEYDOWN:
                    self.key(e.key)
            if not self.paused:
                for _ in range(self.speed):
                    self.step()
            self.render()

    def key(self, k):
        if k == pygame.K_r:
            self.reset()
        elif k == pygame.K_n:
            self.reset(new_rates=True)
        elif k == pygame.K_d:
            self.drift = 0.0 if self.drift else 0.004
            self.world.drift = self.drift
        elif k == pygame.K_s:                               # a surprise: the worst headline goes viral
            worst = int(np.argmin(self.world.rates))
            self.world.rates[worst] = 0.3
        elif k == pygame.K_UP:
            self.speed = min(200, self.speed * 2)
        elif k == pygame.K_DOWN:
            self.speed = max(1, self.speed // 2)
        elif k == pygame.K_SPACE:
            self.paused = not self.paused

    def render(self):
        s = self.screen
        s.fill((14, 16, 24))
        s.blit(self.big.render("BANDIT LAB", True, (255, 200, 120)), (24, 16))
        s.blit(self.font.render(f"visitors {self.visitors:,}   drift {'ON' if self.drift else 'off'}   speed {self.speed}x",
                                True, (180, 190, 210)), (180, 20))
        self.beliefs(24, 60, 600, 300)
        self.regret_chart(660, 60, 556, 300)
        self.share_table(24, 400)
        help_ = ["up/down speed", "space pause", "r restart", "n new headlines", "d drift on/off", "s worst headline goes viral"]
        for i, t in enumerate(help_):
            s.blit(self.font.render(t, True, (120, 130, 150)), (24 + (i % 3) * 300, 700 + 22 * (i // 3)))
        pygame.display.flip()

    def beliefs(self, x, y, w, h):
        """Thompson's Beta belief about each headline, with the true rate as a dashed line."""
        s = self.screen
        pygame.draw.rect(s, (22, 24, 34), (x, y, w, h))
        t = next(p for p in self.players if type(p) is Thompson)
        xs = np.linspace(0.001, 0.3, 300)
        curves = [beta_pdf(xs, a, b) for a, b in zip(t.alpha, t.beta)]
        top = max(c.max() for c in curves)
        for i, c in enumerate(curves):
            pts = [(x + j * w / len(xs), y + h - 10 - (h - 20) * v / top) for j, v in enumerate(c)]
            pygame.draw.lines(s, ARM_COLOURS[i], False, pts, 2)
            tx = x + self.world.rates[i] / 0.3 * w
            for yy in range(y, y + h, 8):
                pygame.draw.line(s, ARM_COLOURS[i], (tx, yy), (tx, yy + 3), 1)
        s.blit(self.font.render("Thompson's belief about each click rate (dashed = truth)", True, (180, 190, 210)), (x, y + h + 4))
        for k in range(0, 31, 5):
            s.blit(self.font.render(f"{k}%", True, (90, 100, 120)), (x + k / 30 * w - 8, y + h - 18))

    def regret_chart(self, x, y, w, h):
        s = self.screen
        pygame.draw.rect(s, (22, 24, 34), (x, y, w, h))
        top = max(max(r[-1] for r in self.regret), 1)
        n = len(self.regret[0])
        stride = max(1, n // 400)
        for r, colour, p in zip(self.regret, COLOURS, self.players):
            pts = [(x + i / max(n - 1, 1) * w, y + h - h * r[i] / top) for i in range(0, n, stride)]
            if len(pts) > 1:
                pygame.draw.lines(s, colour, False, pts, 2)
        s.blit(self.font.render("clicks lost vs. always showing the best (regret)", True, (180, 190, 210)), (x, y + h + 4))

    def share_table(self, x, y):
        s = self.screen
        best = int(np.argmax(self.world.rates))
        s.blit(self.font.render("headline (true click rate)", True, (180, 190, 210)), (x, y))
        for i, title in enumerate(TITLES):
            label = f"{title[:26]:<26} {self.world.rates[i]:5.1%}" + ("  <- best" if i == best else "")
            s.blit(self.font.render(label, True, ARM_COLOURS[i]), (x, y + 26 + 24 * i))
        for j, (p, colour) in enumerate(zip(self.players, COLOURS)):
            cx = x + 420 + j * 158
            s.blit(self.font.render(p.name.replace(" (forgetting)", " forgets"), True, colour), (cx, y))
            total = max(p.pulls.sum(), 1)
            for i in range(len(TITLES)):
                share = p.pulls[i] / total
                pygame.draw.rect(s, (30, 33, 46), (cx, y + 28 + 24 * i, 140, 16))
                pygame.draw.rect(s, ARM_COLOURS[i], (cx, y + 28 + 24 * i, int(140 * share), 16))
            s.blit(self.font.render(f"lost {self.regret[j][-1]:7.1f}", True, colour), (cx, y + 26 + 24 * 6 + 6))


def main():
    App().run()
