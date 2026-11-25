"""A synthetic 'security camera' video for testing: a room with changing light and a visitor.

Normal: daylight drifts slowly, the light flickers, a desk lamp switches on and
off, and the camera adds noise. Anomalous: a person walks in, stands still for a
while, and leaves. Each frame comes with a label (True = person visible).
"""
import numpy as np
from PIL import Image, ImageDraw

H, W = 240, 320


def room(rng):
    img = Image.new("L", (W, H), 120)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 170, W, H], fill=90)                       # floor
    d.rectangle([30, 40, 110, 120], fill=200)                  # window
    d.rectangle([200, 60, 250, 170], fill=70)                  # door
    d.rectangle([140, 130, 230, 175], fill=60)                 # desk
    d.polygon([(255, 130), (275, 130), (270, 95), (260, 95)], fill=150)   # lamp
    base = np.asarray(img, float) / 255
    yy, xx = np.mgrid[0:H, 0:W]
    lamp = np.exp(-((xx - 265) ** 2 + (yy - 140) ** 2) / (2 * 45 ** 2)) * 0.35      # lamp's pool of light
    window = np.exp(-((xx - 70) ** 2 + (yy - 120) ** 2) / (2 * 110 ** 2)) * 0.25    # daylight from the window
    return base, lamp, window


def person(x, y, scale=1.0):
    img = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(img)
    s = scale
    d.ellipse([x - 12 * s, y - 95 * s, x + 12 * s, y - 70 * s], fill=255)    # head
    d.rectangle([x - 18 * s, y - 70 * s, x + 18 * s, y - 25 * s], fill=255)  # body
    d.rectangle([x - 15 * s, y - 25 * s, x - 3 * s, y], fill=255)            # legs
    d.rectangle([x + 3 * s, y - 25 * s, x + 15 * s, y], fill=255)
    return np.asarray(img, float) / 255


def video(frames=900, seed=0, visits=((450, 520, 640), (760, 800, 860))):
    """Yields (frame, has_person). visits: (enter, stop_until, leave) frame numbers."""
    rng = np.random.default_rng(seed)
    base, lamp, window = room(rng)
    lamp_on = False
    for t in range(frames):
        day = 0.75 + 0.25 * np.sin(t / frames * 2 * np.pi * 1.5)               # slow daylight drift
        flicker = 1 + 0.02 * np.sin(t * 2.1) + rng.normal(0, 0.01)
        if rng.random() < 0.01:
            lamp_on = not lamp_on                                              # lamp switched now and then
        frame = (base * day + window * day + lamp * lamp_on) * flicker
        here = False
        for enter, stop, leave in visits:
            if enter <= t < leave:
                here = True
                if t < stop:
                    x = 225 - (t - enter) / (stop - enter) * 100                  # walks in from the door
                else:
                    x = 125
                mask = person(x, 178)
                frame = frame * (1 - mask) + mask * 0.25 * day
        frame = frame + rng.normal(0, 0.02, frame.shape)
        yield np.clip(frame, 0, 1), here
