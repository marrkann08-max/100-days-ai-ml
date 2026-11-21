"""Hiding: least-significant-bit (LSB) steganography.

Each colour value is 8 bits. Changing the last bit changes the value by at
most 1 out of 255, which no one can see. A message's bits go into those last
bits, in an order shuffled by a password, after a 32-bit length header.

Two ways to write a bit:
  replace  - set the last bit to the message bit (classic, easy to detect)
  match    - if the last bit is wrong, add or subtract 1 at random
             (same capacity and invisibility, much harder to detect)
"""
import hashlib

import numpy as np


def _order(n, password):
    seed = int.from_bytes(hashlib.sha256(password.encode()).digest()[:8], "little")
    return np.random.default_rng(seed).permutation(n)


def _bits(data: bytes):
    return np.unpackbits(np.frombuffer(data, np.uint8))


def capacity(img):
    """Bytes that fit in an image (one bit per colour value, minus the header)."""
    return img.size // 8 - 4


def hide(img, message, password="", method="replace", seed=0):
    """img: uint8 array (H, W, 3). Returns a new uint8 array with the message inside."""
    data = message.encode("utf-8") if isinstance(message, str) else bytes(message)
    if len(data) > capacity(img):
        raise ValueError(f"message is {len(data)} bytes; this image holds {capacity(img)}")
    payload = _bits(len(data).to_bytes(4, "big") + data)
    flat = img.reshape(-1).astype(np.int16)
    where = _order(flat.size, password)[: len(payload)]
    current = flat[where] & 1
    if method == "replace":
        flat[where] = (flat[where] & ~1) | payload
    elif method == "match":
        wrong = current != payload
        step = np.random.default_rng(seed).choice([-1, 1], wrong.sum())
        vals = flat[where][wrong] + step
        vals = np.where(vals < 0, 1, np.where(vals > 255, 254, vals))   # stay in range, still flips the bit
        idx = where[wrong]
        flat[idx] = vals
    else:
        raise ValueError(method)
    return flat.astype(np.uint8).reshape(img.shape)


def reveal(img, password=""):
    flat = img.reshape(-1)
    order = _order(flat.size, password)
    header = flat[order[:32]] & 1
    length = int.from_bytes(np.packbits(header).tobytes(), "big")
    if length > capacity(img) or length < 0:
        raise ValueError("no message found (wrong password?)")
    bits = flat[order[32:32 + 8 * length]] & 1
    return np.packbits(bits).tobytes().decode("utf-8", errors="replace")
