import unittest

import torch
from labs import retrieval as r, intervene as i
from labs.tiny_lm import TinyLM, split_data


class ResearchTests(unittest.TestCase):
    def test_temporal_leak(self):
        terms = frozenset(("A", "03", "cost"))
        now = r.Record("A", 3, 7, terms)
        later = r.Record("A", 5, 6, terms)
        c = r.Case("A", 3, (now, later), 7)
        self.assertEqual(r.answer(c, 1, "before"), now)
        self.assertEqual(r.answer(c, 1, "unfiltered"), later)
        self.assertIsNone(r.answer(c, 1, "after"))
        self.assertEqual(r.answer(c, 2, "after"), now)

    def test_abstain(self):
        cases = r.sample(7, 120)
        for policy in ("before", "after"):
            hit, miss, skip, future, util = r.metrics(cases, 1, policy)
            self.assertEqual((miss, future, hit + skip, sum(util)), (0, 0, 120, hit))
        self.assertEqual(r.metrics(cases, 3, "before"), r.metrics(cases, 3, "after"))

    def test_pairing(self):
        self.assertEqual(r.paired_bootstrap([1, 0, 1], [2, 1, 2]), (1, 1, 1))
        with self.assertRaises(ValueError):
            r.paired_bootstrap([1], [1, 2])

    def test_hook_restored(self):
        torch.manual_seed(2)
        model = TinyLM().eval()
        valid = split_data()[1][:8]
        before = model(valid[:, :-1]).detach()
        self.assertEqual(i.intervene(model, valid, 0, "identity"), i.first_token_accuracy(model, valid))
        i.intervene(model, valid, 0, "zero")
        torch.testing.assert_close(before, model(valid[:, :-1]))
