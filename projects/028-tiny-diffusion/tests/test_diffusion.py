import unittest

import torch

from tinydiff.model import Denoiser, mmd, noisy, sample_ddim, sample_ddpm, schedule, time_embedding, train
from tinydiff.shapes import SHAPES, sample


class DiffusionTests(unittest.TestCase):
    def test_schedule_ends_in_noise(self):
        _, _, abar = schedule()
        self.assertGreater(abar[0], 0.99)
        self.assertLess(abar[-1], 0.1)
        self.assertTrue((abar[1:] < abar[:-1]).all())

    def test_forward_process_variance(self):
        _, _, abar = schedule()
        x0 = torch.zeros(20000, 2)
        t = torch.full((20000,), 50)
        xt = noisy(x0, t, abar, torch.randn(20000, 2))
        self.assertAlmostEqual(float(xt.var()), float(1 - abar[50]), delta=0.03)

    def test_time_embedding_shape_and_range(self):
        e = time_embedding(torch.arange(5))
        self.assertEqual(e.shape, (5, 32))
        self.assertTrue((e.abs() <= 1).all())

    def test_mmd_zero_for_same_and_large_for_different(self):
        a = sample("rings", 800, seed=1)
        self.assertLess(mmd(a, a), 1e-6)
        self.assertGreater(mmd(a, torch.randn(800, 2) * 2), 0.02)

    def test_shapes_are_in_range(self):
        for name in SHAPES:
            p = sample(name, 1000)
            self.assertEqual(p.shape, (1000, 2))
            self.assertLess(abs(p).max(), 2.2, name)

    def test_short_training_beats_noise(self):
        data = sample("moons", 5000)
        model, losses = train(data, iters=600, log=None)
        self.assertLess(sum(losses[-50:]) / 50, sum(losses[:50]) / 50)
        ref = sample("moons", 1000, seed=5)
        self.assertLess(mmd(sample_ddpm(model, 1000), ref), mmd(torch.randn(1000, 2), ref))
        self.assertEqual(sample_ddim(model, 10, steps=5).shape, (10, 2))



class ScheduleTests(unittest.TestCase):
    def test_both_schedules_add_noise_steadily(self):
        from tinydiff.model import schedule
        for kind in ("linear", "cosine"):
            with self.subTest(kind):
                betas, alphas, abar = schedule(kind=kind)
                self.assertEqual(len(abar), 100)
                self.assertGreater(float(abar[0]), 0.99)
                self.assertTrue(bool((abar[1:] < abar[:-1]).all()))
                self.assertTrue(bool(((betas > 0) & (betas < 1)).all()))

    def test_only_cosine_ends_at_pure_noise(self):
        from tinydiff.model import schedule
        # sqrt(abar) is the share of the original point left at the last step
        self.assertLess(float(schedule(kind="cosine")[2][-1]) ** 0.5, 0.01)
        self.assertGreater(float(schedule(kind="linear")[2][-1]) ** 0.5, 0.25)    # the original schedule leaves 28%

if __name__ == "__main__":
    unittest.main()
