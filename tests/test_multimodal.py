import math
import unittest

import torch

from labs.multimodal import (
    TEST_OFFSET,
    contrastive_loss,
    make_batch,
    patch_features,
    predict,
    similarity,
    train,
)


class MultimodalTests(unittest.TestCase):
    def test_offset_changes_blue_only(self):
        before, after = patch_features(make_batch(0)), patch_features(make_batch(3))
        self.assertEqual(before.shape, (4, 8))
        torch.testing.assert_close(before[:, :4], torch.eye(4) / 4)
        torch.testing.assert_close(after[:, :4], before[:, :4])
        torch.testing.assert_close(after[:, 4:], torch.eye(4)[[3, 0, 1, 2]])

    def test_pair_loss(self):
        scores = torch.tensor([[math.log(3), 0.0], [0.0, math.log(3)]])
        self.assertAlmostEqual(contrastive_loss(scores).item(), math.log(4 / 3), places=6)
        self.assertGreater(contrastive_loss(scores.flip(0)), contrastive_loss(scores))

    def test_cosine_rescaling(self):
        x = torch.eye(4)
        torch.testing.assert_close(similarity(7 * x, x, 3 * x), similarity(x, x, x))

    def test_no_training_on_test_pairs(self):
        with self.assertRaises(ValueError):
            train(0, (0, TEST_OFFSET))

    def test_retrieval_on_held_out_offset(self):
        old_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            labels = torch.arange(4)
            biased = train(0, (0,))
            varied = train(0, (0, 1, 2))
            torch.testing.assert_close(predict(biased, 0), labels)
            torch.testing.assert_close(predict(biased, TEST_OFFSET), (labels + TEST_OFFSET) % 4)
            torch.testing.assert_close(predict(varied, TEST_OFFSET), labels)
        finally:
            torch.set_num_threads(old_threads)


if __name__ == "__main__":
    unittest.main()
