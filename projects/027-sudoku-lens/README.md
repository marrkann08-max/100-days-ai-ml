# Day 027 — Sudoku Lens

Photograph a sudoku from a newspaper and Sudoku Lens reads it, solves it and writes the answers back onto the photo, in perspective, as if someone had filled it in.

It's a full computer-vision pipeline in about 300 lines, with a twist at the end: **the puzzle checks the reader's work.** When the digit reader isn't sure, sudoku's own rules decide.

![A synthetic phone photo, in a font the reader never trained on, and the same photo with the solution written in](assets/preview.png)

## Run it

Python 3.11 or newer, on Windows (it trains on fonts in `C:\Windows\Fonts`). Tested on Windows 11 with Python 3.14.5.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m sudoku --demo            # synthetic photo -> read -> solve -> show
.venv\Scripts\python -m sudoku my_photo.jpg      # writes solved.png
.venv\Scripts\python -m sudoku --camera          # hold a printed sudoku to the webcam, press space
```

The first run trains the digit reader (about 20 s) and caches it in `models/`.

## How it works

1. **Find the grid.** Adaptive threshold, then the largest contour that simplifies to four corners. On a real photo, that's usually the **sheet of paper**, not the grid. So the reader straightens the sheet, looks inside it for the grid's own thick border, and straightens again (`reader.locate`). That second pass took grid-level accuracy from 5% to 60%.
2. **Straighten.** A perspective transform maps the four corners to a 450 × 450 square: 81 cells of 50 px.
3. **Read each cell.**
   - Trim the edges (grid lines) and mark pixels much darker than the paper.
   - If there's almost no ink, the cell is empty.
   - Otherwise keep the biggest blob that isn't a sliver of grid line, centre it and shrink it to 28 × 28.
   - A small neural network (scikit-learn MLP, 784 → 128 → 10) names the digit.
4. **Train without a dataset.** The reader learns from digits rendered in **10 Windows fonts**, with random size, position, rotation, blur, noise and grid-line fragments. **Four other fonts are kept back** and used only for testing.
5. **Let the puzzle check the reading.** A misread digit almost always breaks the sudoku: a repeat in a row, no solution, or several. If the grid doesn't have *exactly one* solution, the reader tries swapping its least confident digits for its second-best guesses, one cell, then two, then three, until the puzzle has exactly one solution.
6. **Solve** with constraint propagation and backtracking: always fill the cell with the fewest options next. Then **draw** the answers on a blank grid and warp it back onto the photo with the inverse perspective.

## Results

**Single digits** (600 crops each):

| Fonts | Accuracy |
| --- | --- |
| the 10 training fonts (new samples) | 100.0% |
| 4 fonts never seen in training | 99.3% |

**Whole photos**: 60 synthetic phone photos per row, all printed in the unseen fonts, with random rotation, perspective, uneven lighting, blur and noise (`python benchmark.py`):

| Camera tilt (per corner) | Grid found | Cells read right | Grid read perfectly | After sudoku-rule repair | Solved correctly |
| --- | --- | --- | --- | --- | --- |
| ±5% of the grid size | 100% | 97.7% | 72% | **88%** | **88%** |
| ±12% | 97% | 97.3% | 58% | **80%** | **80%** |
| ±20% | 87% | 98.4% | 62% | **73%** | **73%** |

- **99% per digit isn't enough on its own.** A puzzle has about 30 digits, so even 99% per digit leaves only ~74% of grids perfect, and the photos make the reading a bit harder still.
- **The rules of sudoku fix most of the rest**, adding 15–22 points. The typical catches are Bahnschrift's 6 read as 4, and the old-style 3 in Constantia and Candara (which dips below the line) read as 1. Both make the puzzle unsolvable, and the second-best guess fixes them.
- **Steep angles lose the grid itself** (87% found at ±20%) before they hurt the reading.

The photos are synthetic. Real photos add glare, shadows, curled paper and handwriting in some cells, so expect it to be less reliable on those.

### Hints instead of answers

`python -m sudoku photo.jpg --hint` reads the photo but only tells you the next move a person could find, and why:

```
hint: row 2, column 1 can only be 7: every other digit is already in its row, column or box
```

`solver.hint()` looks for the two techniques people learn first: a **naked single** (a cell where only one digit fits) and a **hidden single** (a digit with only one possible cell in a row, column or box). A test plays generated 36-clue puzzles to the end using nothing but hints, checking every hint against the real solution. Hard puzzles eventually run out of singles, and the hint says so instead of guessing.

### When the reading can't be repaired

If the repair step can't find a version of the grid with exactly one solution, `solver.conflicts()` lists every digit that appears twice and where, and the command line prints them:

```
the grid as read breaks the rules, even after trying to repair it:
  5 appears twice in row 6
  5 appears twice in box 4
one of those digits was probably misread: check that part of the photo for glare or shadow
```

That turns "it didn't work" into "look at row 6, on the left", which is usually a shadow or a fold. (Example from a generated puzzle with one digit deliberately misread.)

### How hard does the solver work?

`difficulty.py` counts the solver's guesses (cells where more than one digit was still possible) and dead ends (backtracks) ([table](results/difficulty.md)):

| Puzzles | Clues | Solved without guessing | Guesses | Time |
| --- | ---: | ---: | ---: | ---: |
| generated | 45 | 100% | 0 | 1 ms |
| generated | 35 | 70% | 0.7 | 3 ms |
| generated | 30 | 35% | 3.6 | 7 ms |
| generated | 26 | 0% | 39 | 26 ms |
| generated | 25 | 0% | 43 | 61 ms |
| Arto Inkala's "world's hardest" (2012) | 21 | no | **1,799** | 2.6 s |

Filling the most constrained cell first means easy puzzles never need a guess: every step is forced. Below about 30 clues forced moves run out and it has to try digits and back out. Inkala's puzzle was designed so that simple logic stalls almost immediately, and it takes this solver nearly 1,800 guesses. Photos of newspaper puzzles fall in the 25–35 clue range, so the solve step is never the slow part of reading a photo.

## Tests

```powershell
.venv\Scripts\python -m unittest discover -s tests -v
```

The tests check that generated puzzles have exactly one solution matching the full grid, that invalid grids are rejected, that an empty grid has many solutions, that the grid (not the paper) is located, and end-to-end reading and solving of photos in unseen fonts.
