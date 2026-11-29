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


class TargetTests(unittest.TestCase):
    """The network can predict eps, x0 or v; the samplers must recover the same (eps, x0) from each."""

    class Oracle(torch.nn.Module):
        """Pretends to be a perfect network for one known (x0, eps) pair."""

        def __init__(self, target, x0, eps, abar):
            super().__init__()
            self.target, self.x0, self.eps, self.abar = target, x0, eps, abar

        def forward(self, x, t):
            from tinydiff.model import target_value
            return target_value(self.target, self.x0, self.eps, self.abar[t][:, None])

    def test_every_target_converts_back_to_the_same_eps_and_x0(self):
        from tinydiff.model import predict_eps_x0
        _, _, abar = schedule()
        x0, eps = torch.randn(64, 2), torch.randn(64, 2)
        for t in (0, 50, 99):
            x = noisy(x0, torch.full((64,), t), abar, eps)
            for kind in ("eps", "x0", "v"):
                with self.subTest(kind=kind, t=t):
                    e, x0_hat = predict_eps_x0(self.Oracle(kind, x0, eps, abar), x, t, abar)
                    self.assertTrue(torch.allclose(e, eps, atol=1e-3))
                    self.assertTrue(torch.allclose(x0_hat, x0, atol=1e-3))

    def test_unknown_target_is_rejected(self):
        with self.assertRaises(ValueError):
            Denoiser(target="score")

    def test_x0_and_v_models_train_and_sample(self):
        data = sample("moons", 5000)
        ref = sample("moons", 1000, seed=5)
        for kind in ("x0", "v"):
            with self.subTest(kind):
                model, losses = train(data, iters=600, log=None, target=kind)
                self.assertEqual(model.target, kind)
                self.assertLess(sum(losses[-50:]) / 50, sum(losses[:50]) / 50)
                self.assertLess(mmd(sample_ddpm(model, 1000), ref), mmd(torch.randn(1000, 2), ref))
                self.assertEqual(sample_ddim(model, 10, steps=5).shape, (10, 2))

class ExportTests(unittest.TestCase):
    """The command-line exporter writes a CSV of points from a saved model."""

    def setUp(self):
        import tempfile
        from pathlib import Path
        self.dir = Path(tempfile.mkdtemp())
        model, _ = train(sample("heart", 2000), iters=50, log=None)
        self.model_path = self.dir / "m.pt"
        torch.save(model.state_dict(), self.model_path)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.dir, ignore_errors=True)

    def read(self, path):
        import csv
        with open(path, newline="") as f:
            return list(csv.reader(f))

    def test_writes_header_and_one_row_per_point(self):
        from tinydiff.export import main
        for steps in (100, 10):
            with self.subTest(steps=steps):
                out = self.dir / f"p{steps}.csv"
                main(["heart", "--model", str(self.model_path), "--n", "37", "--steps", str(steps), "--out", str(out)])
                rows = self.read(out)
                self.assertEqual(rows[0], ["x", "y"])
                self.assertEqual(len(rows), 38)
                self.assertTrue(all(len(r) == 2 for r in rows[1:]))

    def test_same_seed_gives_same_points(self):
        from tinydiff.export import main
        a, b = self.dir / "a.csv", self.dir / "b.csv"
        for out in (a, b):
            main(["--model", str(self.model_path), "--n", "20", "--steps", "20", "--seed", "3", "--out", str(out)])
        self.assertEqual(self.read(a), self.read(b))

    def test_rejects_out_of_range_steps(self):
        from tinydiff.export import main
        with self.assertRaises(SystemExit):
            main(["--model", str(self.model_path), "--steps", "0"])


if __name__ == "__main__":
    unittest.main()
