"""Sudoku Lens.

    python -m sudoku photo.jpg            read and solve a photo of a printed sudoku (writes solved.png)
    python -m sudoku photo.jpg --hint     don't spoil it: just the next logical step, and why
    python -m sudoku --demo               make a synthetic photo, read it, solve it, show it
    python -m sudoku --camera             live: hold a printed sudoku up to the webcam, press space
"""
import argparse
import warnings

import cv2
import numpy as np

from .photo import TEST_FONTS, photograph
from .reader import draw_solution, load_model, read_and_repair
from .solver import conflicts, generate, hint

warnings.filterwarnings("ignore")


def show_grid(g):
    for r in range(9):
        print(" ".join(str(d) if d else "." for d in g[r]) if r % 3 else "\n" + " ".join(str(d) if d else "." for d in g[r]))


def solve_photo(gray, model, hint_only=False):
    g, sol, m, fixes = read_and_repair(gray, model)
    if g is None:
        print("couldn't find a sudoku grid in the picture")
        return None
    print("read:")
    show_grid(g)
    for r, c, was, now in fixes:
        print(f"  fixed row {r + 1}, column {c + 1}: read {was}, but the puzzle only works with {now}")
    if sol is None:
        clashes = conflicts(g)
        if clashes:
            print("\nthe grid as read breaks the rules, even after trying to repair it:")
            for kind, number, digit in clashes[:6]:
                print(f"  {digit} appears twice in {kind} {number}")
            print("one of those digits was probably misread: check that part of the photo for glare or shadow")
        else:
            print("\nthe grid as read has no unique solution: check the photo (glare, cut-off edges?)")
        return None
    if hint_only:
        h = hint(g)
        print("\nhint: " + (h[3] if h else "no simple single left; this puzzle needs harder techniques here"))
        return None
    return draw_solution(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), g, sol, m)


def main():
    ap = argparse.ArgumentParser(prog="sudoku")
    ap.add_argument("image", nargs="?")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--camera", action="store_true")
    ap.add_argument("--hint", action="store_true", help="show only the next logical step, not the solution")
    a = ap.parse_args()
    model = load_model()
    if a.demo:
        rng = np.random.default_rng()
        puzzle, _ = generate(int(rng.integers(1e6)))
        photo, _ = photograph(puzzle, TEST_FONTS[int(rng.integers(len(TEST_FONTS)))], rng)
        out = solve_photo(photo, model)
        cv2.imshow("Sudoku Lens (any key to close)", out if out is not None else photo)
        cv2.waitKey(0)
    elif a.camera:
        cap = cv2.VideoCapture(0)
        print("hold the puzzle flat and fill most of the frame, then press SPACE (Q to quit)")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imshow("Sudoku Lens", frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord(" "):
                out = solve_photo(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), model)
                if out is not None:
                    cv2.imshow("Solved", out)
        cap.release()
        cv2.destroyAllWindows()
    elif a.image:
        gray = cv2.imread(a.image, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise SystemExit(f"can't open {a.image}")
        out = solve_photo(gray, model, hint_only=a.hint)
        if out is not None:
            cv2.imwrite("solved.png", out)
            print("\nwrote solved.png")
    else:
        ap.print_help()


main()
