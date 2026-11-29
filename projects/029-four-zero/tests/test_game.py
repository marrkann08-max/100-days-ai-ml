import unittest

from fourzero.game import COLS, ROWS, Board, from_moves


class GameTests(unittest.TestCase):
    def test_discs_stack_and_turns_alternate(self):
        b = from_moves("33")
        self.assertEqual(b.at(0, 3), 1)
        self.assertEqual(b.at(1, 3), -1)
        self.assertEqual(b.player, 1)
        self.assertEqual(b.heights[3], 2)

    def test_horizontal_vertical_and_both_diagonals_win(self):
        self.assertEqual(from_moves("0011223").winner, 1)          # X along the bottom row
        self.assertEqual(from_moves("0101010").winner, 1)          # X up column 0
        self.assertEqual(from_moves("01123223433").winner, 1)      # X rising diagonal (0,0)-(3,3)
        self.assertEqual(from_moves("65543443233").winner, 1)      # mirror image: falling diagonal

    def test_full_column_is_illegal(self):
        b = from_moves("000000")
        self.assertNotIn(0, b.legal())
        with self.assertRaises(ValueError):
            b.play(0)

    def test_no_moves_after_a_win(self):
        b = from_moves("0011223")
        self.assertEqual(b.legal(), [])
        with self.assertRaises(ValueError):
            b.play(4)

    def test_full_board_without_four_is_a_draw(self):
        b = Board()
        seq = [0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 2, 3, 2, 3, 2, 3, 3, 2, 3, 2, 3, 2,
               4, 5, 4, 5, 4, 5, 5, 4, 5, 4, 5, 4, 6, 6, 6, 6, 6, 6]
        for c in seq:
            b.play(c)
        self.assertEqual(b.moves, ROWS * COLS)
        self.assertEqual(b.winner, 0)

    def test_winning_moves_finds_threats_without_changing_the_board(self):
        b = from_moves("001122")
        before = b.cells[:]
        self.assertEqual(b.winning_moves(1), [3])
        self.assertEqual(b.winning_moves(-1), [])
        self.assertEqual(b.cells, before)

    def test_encoding_is_from_the_movers_point_of_view(self):
        b = from_moves("3")                       # X played, O to move
        planes = b.encode()
        self.assertEqual(planes.shape, (2, ROWS, COLS))
        self.assertEqual(planes[1, 0, 3], 1)      # the X disc is "theirs" for O
        self.assertEqual(planes[0].sum(), 0)

    def test_copy_is_independent(self):
        a = from_moves("3")
        b = a.child(4)
        self.assertEqual(a.moves, 1)
        self.assertEqual(b.moves, 2)


if __name__ == "__main__":
    unittest.main()
