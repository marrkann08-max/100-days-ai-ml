import unittest
from pathlib import Path

import numpy as np
import torch

from regrow.model import CHANNELS, CellularAutomaton, damage_circle, hidden_image, seed, to_image
from regrow.targets import SIZE, TARGETS
from regrow.train import loss_per_item, train

MODEL = Path(__file__).resolve().parent.parent / "models" / "flower.pt"


class ModelTests(unittest.TestCase):
    def test_untrained_automaton_does_nothing(self):
        ca = CellularAutomaton()
        x = seed(2, SIZE)
        self.assertTrue(torch.equal(ca(x, 10), x))       # last layer starts at zero

    def test_hidden_view_is_black_where_cells_are_dead(self):
        x = seed(1, SIZE)
        x[0, 5, SIZE // 2, SIZE // 2] = -0.5          # hidden channel 1 negative at the seed
        img = hidden_image(x, 1)
        self.assertEqual(img.shape, (SIZE, SIZE, 3))
        self.assertEqual(int(img.sum()) - int(img[SIZE // 2, SIZE // 2].sum()), 0)
        r, g, b = img[SIZE // 2, SIZE // 2]
        self.assertGreater(b, r)                       # negative shows blue

    def test_seed_is_one_live_cell(self):
        x = seed(1, SIZE)
        self.assertEqual(x.shape, (1, CHANNELS, SIZE, SIZE))
        self.assertEqual(int((x[0, 3] > 0).sum()), 1)

    def test_cells_far_from_life_stay_dead(self):
        torch.manual_seed(0)
        ca = CellularAutomaton()
        torch.nn.init.normal_(ca.dense2.weight, std=0.1)   # a random, non-zero rule
        x = ca(seed(1, SIZE), 1)
        far = x[0, :, :SIZE // 2 - 3]                      # rows well away from the seed
        self.assertEqual(float(far.abs().sum()), 0.0)

    def test_damage_clears_every_channel(self):
        x = torch.ones(1, CHANNELS, SIZE, SIZE)
        d = damage_circle(x, 10, 10, 3)
        self.assertEqual(float(d[0, :, 10, 10].abs().sum()), 0.0)
        self.assertEqual(float(d[0, :, 20, 20].sum()), CHANNELS)

    def test_targets_are_premultiplied_rgba(self):
        for name, make in TARGETS.items():
            t = make()
            self.assertEqual(t.shape, (SIZE, SIZE, 4), name)
            self.assertTrue((t[..., :3] <= t[..., 3:4] + 1e-6).all(), name)

    def test_training_reduces_loss(self):
        ca, history = train("flower", iters=40, log_every=1000)
        self.assertLess(np.mean(history[-10:]), history[0])

    def test_to_image_is_white_where_empty(self):
        img = to_image(torch.zeros(1, CHANNELS, 4, 4))
        self.assertTrue((img == 255).all())


@unittest.skipUnless(MODEL.exists(), "no trained flower model")
class TrainedFlowerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.ca = CellularAutomaton()
        self.ca.load_state_dict(torch.load(MODEL))
        self.target = torch.from_numpy(TARGETS["flower"]()).permute(2, 0, 1)[None]

    def test_grows_the_flower(self):
        with torch.no_grad():
            x = self.ca(seed(1, SIZE), 150)
        self.assertLess(float(loss_per_item(x, self.target)), 0.01)

    def test_heals_a_hole(self):
        with torch.no_grad():
            x = self.ca(seed(1, SIZE), 150)
            hurt = damage_circle(x, SIZE // 2, SIZE // 2 - 3, 6)
            healed = self.ca(hurt, 60)
        self.assertLess(float(loss_per_item(healed, self.target)), float(loss_per_item(hurt, self.target)) / 4)


if __name__ == "__main__":
    unittest.main()
