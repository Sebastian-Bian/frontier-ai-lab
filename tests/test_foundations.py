import math
import unittest
import torch
from labs import first_step as f, learning as m


class FoundationTests(unittest.TestCase):
    def test_logsumexp(self):
        self.assertAlmostEqual(f.objective([10000, 10000]), math.log(2))
        self.assertTrue(math.isfinite(f.objective([-10000, 10000])))
        self.assertAlmostEqual(f.softmax([0, math.log(3)])[1], .75)

    def test_derivatives(self):
        for z in ([0., 0.], [2., -1.], [-1., 0.3]):
            for a, b in zip(f.gradient(z), f.numerical(z)):
                self.assertAlmostEqual(a, b, places=8)
        self.assertEqual(m.autograd_check(), f.gradient([0, 0]))

    def test_loss(self):
        start = [0., 0.]
        trained = f.step(start, 1)
        self.assertLess(f.objective(trained), f.objective(start))
        self.assertGreater(f.objective(trained, (1,)), f.objective(start, (1,)))

    def test_feature(self):
        x, y = m.dataset(64, 101, 0)
        self.assertTrue(torch.equal(m.features(x, "product")[:, 2] > 0, y.bool()))
        for kind in ("linear", "product", "mlp"):
            self.assertEqual(m.build(kind)(m.features(x, kind)).shape, (64, 2))
