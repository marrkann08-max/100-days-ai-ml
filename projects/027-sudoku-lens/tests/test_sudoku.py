import unittest
import warnings

import numpy as np

from sudoku.photo import TEST_FONTS, photograph
from sudoku.reader import locate, read_and_repair, train_model
from sudoku.solver import generate, solve, valid

warnings.filterwarnings("ignore")


class SolverTests(unittest.TestCase):
    def test_generated_puzzle_has_one_solution_matching_the_full_grid(self):
        puzzle, full = generate(3)
        sol, count = solve(puzzle)
        self.assertEqual(count, 1)
        np.testing.assert_array_equal(sol, full)
        self.assertTrue(valid(full) and (full > 0).all())

    def test_invalid_grid_is_rejected(self):
        g = np.zeros((9, 9), int)
        g[0, 0] = g[0, 5] = 7
        self.assertEqual(solve(g), (None, 0))

    def test_empty_grid_has_many_solutions(self):
        self.assertEqual(solve(np.zeros((9, 9), int))[1], 2)


class ReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = train_model(per_digit=150)

    def test_finds_the_grid_not_the_paper(self):
        rng = np.random.default_rng(0)
        puzzle, _ = generate(5)
        photo, corners = photograph(puzzle, TEST_FONTS[0], rng)
        self.assertIsNotNone(locate(photo))

    def test_reads_and_solves_a_photo(self):
        rng = np.random.default_rng(11)
        ok = 0
        for i in range(4):
            puzzle, full = generate(50 + i)
            photo, _ = photograph(puzzle, TEST_FONTS[i % len(TEST_FONTS)], rng, tilt=0.08)
            _, sol, _, _ = read_and_repair(photo, self.model)
            ok += sol is not None and (sol == full).all()
        self.assertGreaterEqual(ok, 3)



class SolverStatsTests(unittest.TestCase):
    def test_easy_puzzle_needs_no_guesses(self):
        from sudoku.solver import generate, solve
        puzzle, full = generate(3, clues=45)
        stats = {}
        sol, count = solve(puzzle, stats=stats)
        self.assertEqual(count, 1)
        self.assertTrue((sol == full).all())
        self.assertEqual(stats["guesses"], 0)
        self.assertEqual(stats["nodes"], (puzzle == 0).sum() + 1)

    def test_empty_grid_has_to_guess(self):
        import numpy as np
        from sudoku.solver import solve
        stats = {}
        solve(np.zeros((9, 9), int), limit=1, stats=stats)
        self.assertGreater(stats["guesses"], 0)


class HintTests(unittest.TestCase):
    def test_hints_are_always_correct_and_finish_easy_puzzles(self):
        from sudoku.solver import generate, hint
        puzzle, full = generate(11, clues=36)
        g = puzzle.copy()
        while (g == 0).any():
            h = hint(g)
            if h is None:
                break
            r, c, d, why = h
            self.assertEqual(d, full[r, c], why)
            g[r, c] = d
        self.assertTrue((g == full).all())

    def test_naked_single_is_explained(self):
        import numpy as np
        from sudoku.solver import hint
        g = np.zeros((9, 9), int)
        g[0, :8] = [1, 2, 3, 4, 5, 6, 7, 8]
        r, c, d, why = hint(g)
        self.assertEqual((r, c, d), (0, 8, 9))
        self.assertIn("can only be 9", why)

    def test_no_hint_on_a_full_grid(self):
        from sudoku.solver import generate, hint
        self.assertIsNone(hint(generate(1)[1]))


class ConflictTests(unittest.TestCase):
    def test_finds_every_clash(self):
        from sudoku.solver import conflicts, generate
        _, full = generate(5)
        self.assertEqual(conflicts(full), [])
        bad = full.copy()
        bad[4, 4] = bad[4, 0]                      # same digit twice in row 5 (and its column/box may clash too)
        found = conflicts(bad)
        self.assertIn(("row", 5, int(bad[4, 0])), found)
        self.assertTrue(any(kind == "column" and number == 5 for kind, number, _ in found))

    def test_empty_cells_are_not_clashes(self):
        import numpy as np
        from sudoku.solver import conflicts
        self.assertEqual(conflicts(np.zeros((9, 9), int)), [])

if __name__ == "__main__":
    unittest.main()
