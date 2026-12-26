"""用确定的结构约束代替脆弱的单次训练分数。"""
import math
import unittest

import torch
from torch.nn import functional as F

from labs.tiny_lm import (
    BOS, SEP, VOCAB, WIDTH, TinyLM, attention, fit_bigram, generate, lm_loss, split_data
)


class TestTinyLM(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.valid, cls.test = split_data()

    def test_partition_by_symbol_set(self):
        seen = set()
        for docs, count in zip((self.train, self.valid, self.test), (46, 12, 12)):
            self.assertEqual(docs.size(), (24 * count, 10))
            self.assertEqual(len(docs.unique(dim=0)), 24 * count)
            self.assertTrue(docs[:, 0].eq(BOS).all())
            self.assertTrue(docs[:, 5].eq(SEP).all())
            self.assertTrue(docs[:, 1:5].eq(docs[:, 6:]).all())
            groups = {tuple(sorted(row)) for row in docs[:, 1:5].tolist()}
            self.assertEqual(len(groups), count)
            self.assertFalse(seen & groups)
            seen.update(groups)

    def test_manual_attention(self):
        q = torch.ones(3, 1)
        k = torch.tensor([[0.], [math.log(3)], [10.]])
        v = torch.tensor([[2.], [6.], [90.]])
        read, weights = attention(q, k, v)
        torch.testing.assert_close(weights[1], torch.tensor([.25, .75, 0.]))
        torch.testing.assert_close(weights.sum(-1), torch.ones(3))
        self.assertEqual(weights.triu(1).count_nonzero().item(), 0)
        self.assertAlmostEqual(read[1].item(), 5., places=5)

    def test_future_tokens_cannot_change_prefix(self):
        model = TinyLM().eval()
        ids = self.valid[:2, :-1]
        changed = ids.clone()
        changed[:, 6:] = (changed[:, 6:] + 1) % BOS
        logits, weights = model(ids, show_weights=True)
        self.assertEqual(weights.shape, (2, 2, 9, 9))
        self.assertEqual(logits.shape, (2, 9, VOCAB))
        torch.testing.assert_close(logits[:, :6], model(changed)[:, :6])

    def test_no_position_first_prediction_is_permutation_invariant(self):
        model = TinyLM(positions=False)
        # 同组 24 种排列在 | 处的预测相同，只允许浮点舍入误差。
        logits = model(self.valid[:24, :6])[:, -1]
        torch.testing.assert_close(logits, logits[0].expand_as(logits), atol=1e-5, rtol=1e-5)

    def test_causal_loss_matches_explicit_prefixes(self):
        model = TinyLM()
        docs = self.train[:3]
        loss = lm_loss(model, docs)
        terms = [F.cross_entropy(model(docs[:, :i])[:, -1], docs[:, i])
                 for i in range(1, docs.size(1))]
        torch.testing.assert_close(loss, torch.stack(terms).mean())
        loss.backward()
        self.assertTrue(torch.isfinite(model.qkv.weight.grad).all())

    def test_greedy_generation_consumes_its_own_predictions(self):
        def increment(ids):
            return F.one_hot((ids + 1) % VOCAB, num_classes=VOCAB).float()

        generated = generate(increment, torch.tensor([[BOS, 2]]), WIDTH)
        self.assertEqual(generated.tolist(), [[3, 4, 5, 6]])
        self.assertTrue(torch.isfinite(lm_loss(fit_bigram(self.train), self.valid)))


if __name__ == "__main__":
    unittest.main()
