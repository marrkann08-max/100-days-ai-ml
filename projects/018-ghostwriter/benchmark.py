"""How well does counting predict text? Bits per character on unseen text.

Compares model orders and training sizes against general-purpose compressors
(a good predictor is a good compressor, and the other way round). Writes
results/bits_per_char.md and results/samples.md.
"""
import bz2
import lzma
import zlib
from pathlib import Path

from ghostwriter.corpus import python_stdlib, readmes
from ghostwriter.model import CharModel

ROOT = Path(__file__).parent
HELD = 20000


def compressed_bpc(text, fn):
    raw = text.encode("utf-8")
    return 8 * len(fn(raw)) / len(text)


def main():
    (ROOT / "results").mkdir(exist_ok=True)
    train, held = python_stdlib()
    held = held[:HELD]
    lines = ["Python standard library: trained on 9 of every 10 files, tested on the 10th "
             f"({len(train):,} training characters, {HELD:,} test characters).", "",
             "| Model | Bits per character |", "| --- | --- |"]
    for name, fn in (("zlib (zip)", lambda b: zlib.compress(b, 9)), ("bz2", lambda b: bz2.compress(b, 9)),
                     ("lzma (xz)", lambda b: lzma.compress(b, preset=9))):
        lines.append(f"| {name}, test text alone | {compressed_bpc(held, fn):.2f} |")
    for order in (1, 2, 3, 4, 5, 6, 7, 8):
        bpc = CharModel(order).fit(train).bits_per_char(held)
        lines.append(f"| {order}-gram (sees {order - 1} characters back) | {bpc:.2f} |")
        print(order, round(bpc, 3))
    lines += ["", "Effect of training size (7-gram):", "", "| Training characters | Bits per character |", "| --- | --- |"]
    for frac in (0.01, 0.05, 0.2, 1.0):
        part = train[: int(len(train) * frac)]
        bpc = CharModel(7).fit(part).bits_per_char(held)
        lines.append(f"| {len(part):,} | {bpc:.2f} |")
        print(frac, round(bpc, 3))
    (ROOT / "results" / "bits_per_char.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    py = CharModel(7).fit(train)
    rt, _ = readmes()
    rd = CharModel(7).fit(rt)
    out = ["# Samples", ""]
    for label, model, prompt in (("Python stdlib, 7-gram", py, "def "), ("Python stdlib, 7-gram", py, "class "),
                                 ("this repo's READMEs, 7-gram", rd, "## How it works\n\n")):
        for temp in (0.3, 0.7, 1.1):
            out += [f"## {label}, temperature {temp}, prompt `{prompt.strip()}`", "", "```",
                    model.generate(prompt, 350, temp, seed=4), "```", ""]
    (ROOT / "results" / "samples.md").write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    main()
