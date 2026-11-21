"""Hiding: least-significant-bit (LSB) steganography.

Each colour value is 8 bits. Changing the last bit changes the value by at
most 1 out of 255, which no one can see. A message's bits go into those last
bits, in an order shuffled by a password, after a 32-bit length header.

Two ways to write a bit:
  replace  - set the last bit to the message bit (classic, easy to detect)
  match    - if the last bit is wrong, add or subtract 1 at random
             (same capacity and invisibility, much harder to detect)

The password also encrypts the message (XOR with a SHA-256 keystream) and
signs it with a 4-byte HMAC tag. Without that, the password only shuffled
where the bits went: the bits themselves were the plain message, and a wrong
password could "reveal" random garbage instead of saying nothing was found.
"""
import hashlib
import hmac

import numpy as np


def _order(n, password):
    seed = int.from_bytes(hashlib.sha256(password.encode()).digest()[:8], "little")
    return np.random.default_rng(seed).permutation(n)


def _bits(data: bytes):
    return np.unpackbits(np.frombuffer(data, np.uint8))


TAG = 4


def _keystream(password, n):
    out = bytearray()
    counter = 0
    while len(out) < n:
        out += hashlib.sha256(f"hidden-ink|{password}|{counter}".encode()).digest()
        counter += 1
    return bytes(out[:n])


def _seal(data, password):
    """Encrypt, then append a tag that only the right password reproduces."""
    secret = bytes(a ^ b for a, b in zip(data, _keystream(password, len(data))))
    tag = hmac.new(password.encode(), data, hashlib.sha256).digest()[:TAG]
    return secret + tag


def _open(sealed, password):
    secret, tag = sealed[:-TAG], sealed[-TAG:]
    data = bytes(a ^ b for a, b in zip(secret, _keystream(password, len(secret))))
    if not hmac.compare_digest(tag, hmac.new(password.encode(), data, hashlib.sha256).digest()[:TAG]):
        raise ValueError("no message found (wrong password?)")
    return data


def capacity(img):
    """Bytes of message that fit (one bit per colour value, minus the length header and the tag)."""
    return img.size // 8 - 4 - TAG


def hide(img, message, password="", method="replace", seed=0):
    """img: uint8 array (H, W, 3). Returns a new uint8 array with the message inside."""
    data = message.encode("utf-8") if isinstance(message, str) else bytes(message)
    if len(data) > capacity(img):
        raise ValueError(f"message is {len(data)} bytes; this image holds {capacity(img)}")
    sealed = _seal(data, password)
    payload = _bits(len(sealed).to_bytes(4, "big") + sealed)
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
    """The hidden message as text."""
    return reveal_bytes(img, password).decode("utf-8", errors="replace")


def reveal_bytes(img, password=""):
    """The hidden message as raw bytes (use this for hidden files)."""
    flat = img.reshape(-1)
    order = _order(flat.size, password)
    header = flat[order[:32]] & 1
    length = int.from_bytes(np.packbits(header).tobytes(), "big")
    if not TAG <= length <= capacity(img) + TAG:
        raise ValueError("no message found (wrong password?)")
    bits = flat[order[32:32 + 8 * length]] & 1
    return _open(np.packbits(bits).tobytes(), password)
