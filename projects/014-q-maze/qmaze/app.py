"""Pygame window: the maze, the agent, and its value map, all live."""
import numpy as np
import pygame

from .agent import Agent
from .maze import ARROWS, FLOOR, LAVA, WALL, generate, shortest_path

CELL = 34
PANEL = 340
BG = (14, 16, 24)


def value_colour(v, lo, hi):
    if np.isnan(v):
        return (28, 30, 40)
    t = 0.0 if hi <= lo else (v - lo) / (hi - lo)
    t = min(1.0, max(0.0, t))
    # deep blue (low value) -> teal -> gold (high value)
    stops = [(0, (30, 34, 80)), (0.55, (30, 140, 150)), (1.0, (255, 200, 80))]
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        if t <= t1:
            k = (t - t0) / (t1 - t0)
            return tuple(int(a + (b - a) * k) for a, b in zip(c0, c1))
    return stops[-1][1]


class App:
    def __init__(self):
        pygame.init()
        self.seed = 0
        self.new_maze()
        pygame.display.set_caption("Q-Maze — watch a Q-learning agent learn")
        self.font = pygame.font.SysFont("consolas", 17)
        self.small = pygame.font.SysFont("segoeuisymbol", 15)
        self.clock = pygame.time.Clock()
        self.speed_i = 2
        self.show_arrows = True
        self.show_values = True
        self.paused = False

    SPEEDS = [1, 5, 25, 100, 400, 2000]

    def fresh_agent(self):
        method = getattr(self, "method", "q")
        self.agent = Agent(self.grid, self.start, self.goal, seed=self.seed, method=method,
                           alpha=0.5 if method == "q" else 0.1)      # SARSA needs a gentler rate (see README)
        self.optimal_at = None

    def new_maze(self, seed=None):
        if seed is not None:
            self.seed = seed
        self.grid, self.start, self.goal = generate(15, 21, seed=self.seed)
        self.best = len(shortest_path(self.grid, self.start, self.goal)) - 1
        self.fresh_agent()
        h, w = self.grid.shape
        self.screen = pygame.display.set_mode((w * CELL + PANEL, max(h * CELL, 560)))

    def run(self):
        while True:
            self.clock.tick(60)
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    pygame.quit()
                    return
                self.handle(e)
            if not self.paused:
                for _ in range(self.SPEEDS[self.speed_i]):
                    self.agent.step()
            self.render()

    def handle(self, e):
        if e.type == pygame.MOUSEBUTTONDOWN:
            c, r = e.pos[0] // CELL, e.pos[1] // CELL
            h, w = self.grid.shape
            if 0 < r < h - 1 and 0 < c < w - 1 and (r, c) not in (self.start, self.goal):
                if e.button == 1:      # toggle wall
                    self.grid[r, c] = FLOOR if self.grid[r, c] == WALL else WALL
                elif e.button == 3:    # toggle lava
                    self.grid[r, c] = FLOOR if self.grid[r, c] == LAVA else LAVA
                path = shortest_path(self.grid, self.start, self.goal)
                self.best = len(path) - 1 if path else 0
                self.agent.epsilon = max(self.agent.epsilon, 0.3)   # the world changed: explore again
        if e.type != pygame.KEYDOWN:
            return
        if e.key == pygame.K_UP:
            self.speed_i = min(len(self.SPEEDS) - 1, self.speed_i + 1)
        elif e.key == pygame.K_DOWN:
            self.speed_i = max(0, self.speed_i - 1)
        elif e.key == pygame.K_n:
            self.new_maze(self.seed + 1)
        elif e.key == pygame.K_r:
            self.fresh_agent()
        elif e.key == pygame.K_m:
            self.method = "sarsa" if getattr(self, "method", "q") == "q" else "q"
            self.fresh_agent()
        elif e.key == pygame.K_a:
            self.show_arrows = not self.show_arrows
        elif e.key == pygame.K_v:
            self.show_values = not self.show_values
        elif e.key == pygame.K_e:
            self.agent.epsilon = 0.5
        elif e.key == pygame.K_SPACE:
            self.paused = not self.paused

    def render(self):
        s = self.screen
        s.fill(BG)
        a = self.agent
        vals = a.values()
        finite = vals[np.isfinite(vals) & (self.grid == FLOOR)]
        lo, hi = (finite.min(), finite.max()) if finite.size else (0, 1)
        h, w = self.grid.shape
        greedy = set(a.greedy_path())
        for r in range(h):
            for c in range(w):
                rect = (c * CELL, r * CELL, CELL - 1, CELL - 1)
                kind = self.grid[r, c]
                if kind == WALL:
                    pygame.draw.rect(s, (46, 50, 64), rect)
                    continue
                if kind == LAVA:
                    pygame.draw.rect(s, (200, 60, 40), rect)
                    continue
                colour = value_colour(vals[r, c], lo, hi) if self.show_values else (24, 26, 36)
                pygame.draw.rect(s, colour, rect)
                if self.show_arrows and np.any(a.q[r, c] != 0):
                    arrow = ARROWS[int(np.argmax(a.q[r, c]))]
                    tone = (255, 255, 255) if (r, c) in greedy else (10, 12, 20)
                    s.blit(self.small.render(arrow, True, tone), (c * CELL + 10, r * CELL + 6))
        for (r, c), colour in ((self.start, (120, 200, 255)), (self.goal, (120, 255, 140))):
            pygame.draw.rect(s, colour, (c * CELL + 4, r * CELL + 4, CELL - 9, CELL - 9), 3)
        pr, pc = a.pos
        pygame.draw.circle(s, (255, 255, 255), (pc * CELL + CELL // 2, pr * CELL + CELL // 2), CELL // 3)
        self.render_panel(w * CELL + 20)
        pygame.display.flip()

    def render_panel(self, x):
        a, s = self.agent, self.screen
        recent = a.outcomes[-50:]
        last = a.history[-1] if a.history else 0
        greedy = a.greedy_path()
        solved = greedy[-1] == self.goal
        if solved and len(greedy) - 1 == self.best and self.optimal_at is None:
            self.optimal_at = a.episode
        elif not (solved and len(greedy) - 1 == self.best):
            self.optimal_at = None                        # lost it again (e.g. after a maze edit)
        lines = [
            ("Q-MAZE", (255, 200, 120)),
            (f"learning    {'Q-learning' if a.method == 'q' else 'SARSA'} (alpha {a.alpha})", None),
            ("", None),
            (f"episode     {a.episode}", None),
            (f"epsilon     {a.epsilon:.2f}", None),
            (f"speed       {self.SPEEDS[self.speed_i]} steps/frame", None),
            (f"last run    {last} steps", None),
            (f"best known  {len(greedy) - 1 if solved else '-'} steps", (120, 255, 140) if solved else None),
            (f"shortest    {self.best} steps", None),
            (f"optimal at  {'episode ' + str(self.optimal_at) if self.optimal_at is not None else '-'}",
             (120, 255, 140) if self.optimal_at is not None else None),
            (f"last 50     {recent.count('goal')} goal / {recent.count('lava')} lava", None),
            ("", None),
            ("up/down  speed", None), ("space    pause", None), ("n        new maze", None),
            ("r        forget everything", None), ("m        Q-learning / SARSA", None), ("e        explore again", None),
            ("a / v    arrows / values", None), ("click    add/remove wall", None),
            ("r-click  add/remove lava", None),
        ]
        for i, (text, colour) in enumerate(lines):
            s.blit(self.font.render(text, True, colour or (180, 190, 210)), (x, 20 + 22 * i))
        self.render_chart(x, 20 + 22 * len(lines) + 10, 290, 100)

    def render_chart(self, x, y, w, h):
        s = self.screen
        pygame.draw.rect(s, (24, 26, 36), (x, y, w, h))
        hist = self.agent.history[-200:]
        if len(hist) > 1:
            top = max(max(hist), 1)
            pts = [(x + i * w / (len(hist) - 1), y + h - h * v / top) for i, v in enumerate(hist)]
            pygame.draw.lines(s, (120, 200, 255), False, pts, 1)
            best_y = y + h - h * self.best / top
            pygame.draw.line(s, (120, 255, 140), (x, best_y), (x + w, best_y), 1)
        s.blit(self.font.render("steps per episode (green: shortest)", True, (120, 130, 150)), (x, y + h + 4))


def main():
    App().run()
