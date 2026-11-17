"""Is 0.75 the right Kneser-Ney discount?

The discount is how much count is taken from every seen character and handed
to the shorter contexts. 0.75 is the textbook value for word models. This
sweeps it for the 7-gram character model on Python's standard library.
Fitting is done once; only the discount changes. Writes results/discount.md.
"""
from pathlib import Path

from ghostwriter.corpus import python_stdlib
from ghostwriter.model import CharModel

DISCOUNTS = [0.3, 0.5, 0.65, 0.75, 0.85, 0.9, 0.95, 0.99]
HELD = 20000


def main():
    train, held = python_stdlib()
    held = held[:HELD]
    model = CharModel(7).fit(train)
    rows = []
    for d in DISCOUNTS:
        model.discount = d
        model._cache = {}
        rows.append((d, model.bits_per_char(held)))
        print(d, round(rows[-1][1], 4), flush=True)
    best = min(rows, key=lambda r: r[1])
    lines = ["# Kneser-Ney discount", "", f"7-gram, Python standard library, {HELD:,} held-out characters.", "",
             "| Discount | Bits per character |", "| ---: | ---: |"]
    lines += [f"| {d}{' (default)' if d == 0.75 else ''} | {'**' if (d, b) == best else ''}{b:.3f}{'**' if (d, b) == best else ''} |"
              for d, b in rows]
    out = Path(__file__).with_name("results")
    (out / "discount.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
