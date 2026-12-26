import math
import unittest

from labs.budget import (
    GIB,
    adam_bytes,
    cache_bytes,
    online_attention,
    oss_cache,
    train_flops,
    v3_matrices,
)


class BudgetTests(unittest.TestCase):
    def test_compute_is_not_memory(self):
        self.assertEqual(train_flops(1_000_000_000, 20_000_000_000), 120_000_000_000_000_000_000)
        self.assertEqual(train_flops(2, 10), train_flops(4, 5))
        self.assertEqual(adam_bytes(2), 32)

    def test_cache_shape_and_precision(self):
        self.assertEqual(cache_bytes(1, 8192, 32, 2 * 32 * 128), 4 * GIB)
        self.assertEqual(cache_bytes(4, 8192, 32, 2 * 8 * 128), 4 * GIB)
        self.assertEqual(cache_bytes(1, 8192, 32, 2 * 8 * 128, item_bytes=1), GIB // 2)

    def test_window_saturates(self):
        self.assertEqual(oss_cache(1, 128), 36 * 128 * 1024 * 2)
        self.assertEqual(oss_cache(1, 129) - oss_cache(1, 128), 18 * 1024 * 2)
        self.assertEqual(oss_cache(4, 8192), 4 * oss_cache(1, 8192))

    def test_v3_rounding_and_expert_ratio(self):
        total, active = v3_matrices(), v3_matrices(active=True)
        self.assertEqual(round(sum(total.values()) / 1e9), 671)
        self.assertEqual(round(sum(active.values()) / 1e9), 37)
        self.assertEqual(9 * total["experts"], 257 * active["experts"])
        self.assertEqual(total["MLA"], active["MLA"])

    def test_online_matches_stable_batch(self):
        pairs = [(1000, 1), (998, -2), (1005, 5)]
        weights = [math.exp(x - 1005) for x, _ in pairs]
        reference = sum(w * v for w, (_, v) in zip(weights, pairs)) / sum(weights)
        self.assertAlmostEqual(online_attention(iter(pairs)), reference)
        self.assertAlmostEqual(online_attention(reversed(pairs)), reference)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            online_attention([])
        with self.assertRaises(ValueError):
            cache_bytes(2, -1, 32, 10)


if __name__ == "__main__":
    unittest.main()
