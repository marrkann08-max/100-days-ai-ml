"""Pygame window: draw on the left, guesses update live on the right. Teach it with Tab."""
import numpy as np
import pygame

from .doodles import CLASSES, rasterise
from .model import CACHE, guess, load_or_train, teach

CANVAS, PANEL = 640, 360
INK, PAPER = (30, 34, 48), (246, 243, 236)


class App:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Sketch Guess — draw something")
        self.screen = pygame.display.set_mode((CANVAS + PANEL, CANVAS))
        self.font = pygame.font.SysFont("consolas", 18)
        self.big = pygame.font.SysFont("consolas", 34, bold=True)
        self.clock = pygame.time.Clock()
        self.model = load_or_train()
        self.strokes = []
        self.current = None
        self.guesses = []
        self.teaching = False
        self.teach_i = 0
        self.message = ""

    def run(self):
        while True:
            self.clock.tick(60)
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE and not self.teaching):
                    pygame.quit()
                    return
                self.handle(e)
            self.render()

    def all_strokes(self):
        out = [np.array(s, float) for s in self.strokes]
        if self.current and len(self.current) > 1:
            out.append(np.array(self.current, float))
        return out

    def handle(self, e):
        if self.teaching and e.type == pygame.KEYDOWN:
            if e.key in (pygame.K_UP, pygame.K_LEFT):
                self.teach_i = (self.teach_i - 1) % len(CLASSES)
            elif e.key in (pygame.K_DOWN, pygame.K_RIGHT, pygame.K_TAB):
                self.teach_i = (self.teach_i + 1) % len(CLASSES)
            elif e.key == pygame.K_RETURN:
                label = CLASSES[self.teach_i]
                teach(self.model, self.all_strokes(), label)
                self.message = f"learned that as a {label}"
                self.teaching = False
                self.guesses = guess(self.model, self.all_strokes())
            elif e.key == pygame.K_ESCAPE:
                self.teaching = False
            return
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and e.pos[0] < CANVAS:
            self.current = [e.pos]
            self.message = ""
        elif e.type == pygame.MOUSEMOTION and self.current is not None:
            if np.hypot(*np.subtract(e.pos, self.current[-1])) > 2:
                self.current.append(e.pos)
                if len(self.current) % 4 == 0:
                    self.guesses = guess(self.model, self.all_strokes())
        elif e.type == pygame.MOUSEBUTTONUP and e.button == 1 and self.current is not None:
            if len(self.current) > 1:
                self.strokes.append(self.current)
            self.current = None
            self.guesses = guess(self.model, self.all_strokes())
        elif e.type == pygame.KEYDOWN:
            if e.key in (pygame.K_c, pygame.K_SPACE):
                self.strokes, self.guesses, self.message = [], [], ""
            elif e.key == pygame.K_z and self.strokes:
                self.strokes.pop()
                self.guesses = guess(self.model, self.all_strokes())
            elif e.key == pygame.K_TAB and self.strokes:
                self.teaching = True
                if self.guesses:
                    self.teach_i = CLASSES.index(self.guesses[0][0])
            elif e.key == pygame.K_x:
                CACHE.unlink(missing_ok=True)
                self.model = load_or_train()
                self.message = "forgot everything you taught it"

    def render(self):
        s = self.screen
        pygame.draw.rect(s, PAPER, (0, 0, CANVAS, CANVAS))
        for stroke in self.strokes + ([self.current] if self.current else []):
            if len(stroke) > 1:
                pygame.draw.lines(s, INK, False, stroke, 6)
        x = CANVAS + 20
        pygame.draw.rect(s, (18, 20, 28), (CANVAS, 0, PANEL, CANVAS))
        s.blit(self.font.render("SKETCH GUESS", True, (255, 200, 120)), (x, 20))
        if self.guesses:
            name, p = self.guesses[0]
            head = f"a {name}?" if p > 0.5 else f"maybe a {name}?"
            s.blit(self.big.render(head, True, (240, 240, 250)), (x, 56))
            for i, (n, p) in enumerate(self.guesses):
                y = 120 + 34 * i
                pygame.draw.rect(s, (40, 44, 58), (x, y, 300, 24))
                pygame.draw.rect(s, (90, 170, 255) if i == 0 else (90, 110, 150), (x, y, int(300 * p), 24))
                s.blit(self.font.render(f"{n:<10} {p:5.0%}", True, (240, 240, 250)), (x + 8, y + 2))
            strokes = self.all_strokes()
            if strokes:
                img = (rasterise(strokes) * 255).astype(np.uint8)
                surf = pygame.surfarray.make_surface(np.repeat(img.T[:, :, None], 3, 2))
                s.blit(pygame.transform.scale(surf, (112, 112)), (x, 300))
                s.blit(self.font.render("what the model sees", True, (120, 130, 150)), (x + 124, 340))
                s.blit(self.font.render("(28 x 28 pixels)", True, (120, 130, 150)), (x + 124, 362))
        else:
            s.blit(self.font.render("draw one of these:", True, (180, 190, 210)), (x, 60))
            for i, n in enumerate(CLASSES):
                s.blit(self.font.render(n, True, (140, 150, 170)), (x + (i % 2) * 150, 92 + 26 * (i // 2)))
        if self.teaching:
            pygame.draw.rect(s, (30, 34, 48), (x - 10, 430, PANEL - 20, 110))
            s.blit(self.font.render("what is it?  arrows to pick", True, (255, 200, 120)), (x, 440))
            s.blit(self.big.render(f"< {CLASSES[self.teach_i]} >", True, (240, 240, 250)), (x, 470))
            s.blit(self.font.render("enter = teach   esc = cancel", True, (180, 190, 210)), (x, 512))
        else:
            for i, t in enumerate(["drag   draw", "z      undo stroke", "space  clear", "tab    teach it this drawing",
                                   "x      forget what you taught"]):
                s.blit(self.font.render(t, True, (120, 130, 150)), (x, 450 + 22 * i))
        if self.message:
            s.blit(self.font.render(self.message, True, (126, 232, 200)), (x, 420))
        pygame.display.flip()


def main():
    App().run()
