"""检查提示、标签、梯度和适配器开关。"""
import unittest

import torch
from torch.nn import functional as F

from labs.finetune import PROMPT, adapt, answer_loss, finetune, new_task
from labs.tiny_lm import BOS, SEP, TinyLM, split_data


class TestFinetune(unittest.TestCase):
    def setUp(self):
        self.base = TinyLM()
        self.docs = split_data()[0][:8]

    def test_reversal_preserves_original_examples(self):
        rev = new_task(self.docs, "reverse")
        self.assertTrue(self.docs[:, 5].eq(SEP).all())
        self.assertTrue(rev[:, 5].eq(BOS).all())
        self.assertTrue(rev[:, :5].eq(self.docs[:, :5]).all())
        self.assertTrue(rev[:, 6:].eq(self.docs[:, 1:5].flip(1)).all())

    def test_shift_wraps_h_to_a(self):
        docs = torch.tensor([[BOS, 7, 2, 5, 6, SEP, 7, 2, 5, 6]])
        shifted = new_task(docs, "shift")
        self.assertEqual(shifted[0].tolist(), [BOS, 7, 2, 5, 6, BOS, 0, 3, 6, 7])

    def test_answer_loss_matches_explicit_prefixes(self):
        docs = new_task(self.docs, "reverse")
        terms = [F.cross_entropy(self.base(docs[:, :i])[:, -1], docs[:, i])
                 for i in range(PROMPT, docs.size(1))]
        torch.testing.assert_close(answer_loss(self.base, docs), torch.stack(terms).mean())

    def test_zero_update_and_gradients(self):
        model = adapt(self.base, "lora", rank=4)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 512)
        ids = self.docs[:, :-1]
        torch.testing.assert_close(self.base(ids), model(ids))
        answer_loss(model, new_task(self.docs, "reverse")).backward()
        self.assertIsNone(model.qkv.base.weight.grad)
        self.assertFalse(model.qkv.a.grad.any())
        self.assertGreater(model.qkv.b.grad.abs().sum().item(), 0)

    def test_disable_restores_base_after_finetuning(self):
        model = adapt(self.base, "lora", rank=2, mix=True)
        finetune(model, self.docs, steps=3, lr=0.01, seed=12, replay=True)
        ids = self.docs[:, :-1]
        self.assertFalse(torch.equal(model(ids), self.base(ids)))
        model.qkv.enabled = False
        model.mix.enabled = False
        torch.testing.assert_close(model(ids), self.base(ids), atol=0, rtol=0)

    def test_frozen_and_full_have_separate_parameters(self):
        frozen = adapt(self.base, "frozen")
        full = adapt(self.base, "full")
        self.assertFalse(any(p.requires_grad for p in frozen.parameters()))
        self.assertTrue(all(p.requires_grad for p in full.parameters()))
        finetune(full, self.docs, steps=2, lr=0.01, seed=12)
        self.assertFalse(torch.equal(self.base.qkv.weight, full.qkv.weight))
        torch.testing.assert_close(frozen.qkv.weight, self.base.qkv.weight)


if __name__ == "__main__":
    unittest.main()
