"""Demo pictures drawn in code: a parrot-coloured bird, a sunflower and a lighthouse at dusk."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

S = 360


def _finish(img, rng, blur=1.2):
    a = np.asarray(img.filter(ImageFilter.GaussianBlur(blur)), float)
    return np.clip(a + rng.normal(0, 3, a.shape), 0, 255) / 255


def sunflower(seed=0):
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (S, S), (70, 130, 200))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 250, S, S], fill=(60, 120, 60))
    d.rectangle([175, 180, 185, S], fill=(50, 110, 40))
    d.ellipse([110, 230, 178, 262], fill=(70, 140, 50))
    for i in range(22):
        a = i * 2 * np.pi / 22
        cx, cy = 180 + 70 * np.cos(a), 130 + 70 * np.sin(a)
        d.ellipse([cx - 22, cy - 22, cx + 22, cy + 22], fill=(250, 200 + int(30 * np.sin(3 * a)), 40))
    d.ellipse([125, 75, 235, 185], fill=(110, 60, 20))
    for i in range(160):                                    # Fibonacci seed pattern
        r = 3.6 * np.sqrt(i)
        a = i * 2.39996
        d.ellipse([180 + r * np.cos(a) - 2, 130 + r * np.sin(a) - 2, 180 + r * np.cos(a) + 2, 130 + r * np.sin(a) + 2], fill=(60, 30, 10))
    return _finish(img, rng)


def lighthouse(seed=1):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, S)[:, None, None]
    sky = (np.array([30, 30, 80]) * (1 - t) + np.array([240, 150, 110]) * t).repeat(S, 1)
    img = Image.fromarray(sky.astype(np.uint8))
    d = ImageDraw.Draw(img)
    d.polygon([(0, 270), (90, 230), (170, 250), (170, S), (0, S)], fill=(60, 50, 60))
    d.rectangle([0, 280, S, S], fill=(30, 50, 90))
    d.polygon([(110, 240), (150, 240), (142, 110), (118, 110)], fill=(235, 235, 230))
    for y in (140, 180, 220):
        d.polygon([(116 - (y - 110) * 0.03, y), (144 + (y - 110) * 0.03, y), (145 + (y - 100) * 0.03, y + 14), (115 - (y - 100) * 0.03, y + 14)], fill=(200, 40, 40))
    d.rectangle([114, 95, 146, 112], fill=(255, 240, 150))
    d.polygon([(110, 95), (150, 95), (130, 75)], fill=(40, 40, 50))
    d.polygon([(146, 100), (S, 60), (S, 140)], fill=(255, 230, 160))
    for _ in range(40):
        x, y = rng.uniform(0, S), rng.uniform(290, S)
        d.line([(x, y), (x + rng.uniform(10, 30), y)], fill=(200, 170, 140), width=2)
    return _finish(img, rng)


def bird(seed=2):
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (S, S), (220, 235, 210))
    d = ImageDraw.Draw(img)
    d.line([(0, 300), (S, 260)], fill=(110, 80, 50), width=14)
    for i in range(6):
        x = 30 + i * 60
        d.ellipse([x, 230 - i * 5, x + 40, 260 - i * 5], fill=(80, 160, 70))
    d.polygon([(150, 270), (130, 345), (165, 340), (185, 275)], fill=(40, 90, 200))         # tail
    d.ellipse([120, 120, 230, 280], fill=(220, 40, 40))                                     # body
    d.ellipse([150, 160, 240, 270], fill=(250, 200, 40))                                    # wing
    d.ellipse([190, 70, 270, 150], fill=(230, 50, 40))                                      # head
    d.ellipse([228, 92, 248, 112], fill=(255, 255, 255))
    d.ellipse([235, 98, 245, 108], fill=(10, 10, 10))
    d.polygon([(262, 100), (300, 120), (262, 135)], fill=(240, 200, 120))                   # beak
    return _finish(img, rng)


SCENES = {"bird": bird, "sunflower": sunflower, "lighthouse": lighthouse}
