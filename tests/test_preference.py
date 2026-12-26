"""用独立的数值差分和概率公式检验第 07–08 课。"""

import math
import unittest

from labs.preference import (
    LONG_WINS, SHORT_WINS, advantages, dpo_loss_grad, evaluate, fit,
    log_odds, simulate,
)


class TestPreference(unittest.TestCase):
    def test_gradient_matches_central_difference(self):
        pairs = [SHORT_WINS, LONG_WINS, SHORT_WINS]
        w = [0.3, -0.2]
        h = 1e-5
        _, grad = dpo_loss_grad(w, pairs, beta=0.7)
        for i in range(2):
            plus, minus = w.copy(), w.copy()
            plus[i] += h
            minus[i] -= h
            high = dpo_loss_grad(plus, pairs, beta=0.7)[0]
            low = dpo_loss_grad(minus, pairs, beta=0.7)[0]
            self.assertAlmostEqual(grad[i], (high - low) / (2 * h), places=8)

    def test_large_logits_stay_finite(self):
        for sign in (-1, 1):
            loss, grad = dpo_loss_grad((sign * 1000, 0), [LONG_WINS])
            self.assertTrue(all(math.isfinite(x) for x in (loss, *grad)))

    def test_length_confounding(self):
        biased = fit([LONG_WINS, LONG_WINS])
        balanced = fit([LONG_WINS, SHORT_WINS])
        self.assertLess(log_odds(biased, SHORT_WINS), 0)
        self.assertAlmostEqual(balanced[1], 0)
        self.assertGreater(log_odds(balanced, SHORT_WINS), 0)

    def test_group_advantages(self):
        self.assertEqual(advantages([1, 1, 0, 0]), [1, 1, -1, -1])
        self.assertEqual(advantages([0, 0]), [0, 0])

    def test_selector_and_tie(self):
        self.assertEqual(evaluate(["1", "3"]), (True, True, False))
        self.assertEqual(evaluate(["3", "1"]), (True, False, False))

    def test_budget_matches_analytic_probabilities(self):
        # 4000 次独立重复的最坏标准误约 0.008，容许 0.04 误差。
        weak = simulate(trials=4000)
        strong = simulate(trials=4000, trap_score=0.6)
        for k, (coverage, vote, best) in weak.items():
            self.assertAlmostEqual(coverage, 1 - 0.60**k, delta=0.04)
            self.assertAlmostEqual(best, 0.95**k - 0.55**k, delta=0.04)
            self.assertEqual(strong[k], (coverage, vote, coverage))


if __name__ == "__main__":
    unittest.main()
