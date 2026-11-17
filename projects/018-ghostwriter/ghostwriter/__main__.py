"""Ghostwriter command line.

    python -m ghostwriter                       learn Python's standard library, then write from your prompts
    python -m ghostwriter --corpus readmes      learn this repo's READMEs instead
    python -m ghostwriter --corpus D:\\poems     learn every .txt file in a folder
    python -m ghostwriter --temp 1.2            wilder (0 = always the likeliest character)
    python -m ghostwriter --surprise FILE.py    rank a file's lines by how surprising they are (typo finder)
"""
import argparse
import time

from .corpus import load
from .model import CharModel


def main():
    ap = argparse.ArgumentParser(prog="ghostwriter")
    ap.add_argument("--corpus", default="python")
    ap.add_argument("--order", type=int, default=7, help="characters of context, plus one")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--length", type=int, default=400)
    ap.add_argument("--surprise", metavar="FILE", help="list the most surprising lines of FILE and exit")
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()

    started = time.time()
    train, held = load(args.corpus)
    model = CharModel(args.order).fit(train)
    print(f"learned {len(train):,} characters in {time.time() - started:.1f}s; "
          f"on unseen text it needs {model.bits_per_char(held[:20000]):.2f} bits per character")
    if args.surprise:
        from pathlib import Path
        text = Path(args.surprise).read_text(encoding="utf-8", errors="replace")
        print(f"\nmost surprising lines in {args.surprise} (bits per character; this corpus averages about 1.7):\n")
        for number, bpc, line in model.line_surprise(text)[:args.top]:
            print(f"{number:>5}  {bpc:5.2f}  {line.strip()[:90]}")
        return
    print("type the start of something (empty line = surprise me, 't 1.2' = set temperature, Ctrl+C to quit)\n")
    temp = args.temp
    while True:
        try:
            prompt = input("> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if prompt.startswith("t ") and prompt[2:].replace(".", "", 1).isdigit():
            temp = float(prompt[2:])
            print(f"temperature {temp}")
            continue
        print(model.generate(prompt.replace("\\n", "\n"), args.length, temp))
        print()


main()
