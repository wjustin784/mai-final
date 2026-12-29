"""No GPU needed:  python -m unittest tests.test_boundary"""
import unittest
from types import SimpleNamespace as NS

import torch

from analyze_boundary import auc
from boundary import candidates, reasoning
from mmdiag.interventions.base import Intervention
from mmdiag.interventions.sample import Sample, draw


class Control(unittest.TestCase):
    def test_draw_follows_the_probabilities_and_the_cutoff(self):
        p = torch.tensor([.6, .35, .05])   # the last one is below 0.1 x the top
        u = torch.rand(20000, 3, generator=torch.Generator().manual_seed(0))
        pick = draw(p.log().expand(20000, 3), u, 1.0, .1).argmax(-1)
        self.assertEqual((pick == 2).sum(), 0)
        self.assertAlmostEqual((pick == 0).float().mean().item(), .6 / .95, delta=.02)

    def test_result_does_not_depend_on_batching(self):
        logits = torch.zeros(1, 50)
        def picks(ids, k):
            s = Sample(NS(device='cpu'), {'temperature': 1.0, 'beta': .1, 'draw': k}, 42)
            s.contrast_inputs(None, None, ids)
            return torch.stack([s.choose(logits.expand(len(ids), -1)).argmax(-1) for _ in range(5)], 1).tolist()
        self.assertEqual(picks(['a', 'b'], 1)[1], picks(['b'], 1)[0])
        self.assertNotEqual(picks(['a'], 1), picks(['a'], 2))

    def test_other_methods_are_untouched(self):
        x = torch.randn(2, 5)
        self.assertIs(Intervention(None, {}, 0).choose(x), x)


class Signals(unittest.TestCase):
    def test_candidates(self):
        item = lambda kind, answer, choices='': NS(answer_type=kind, answer=answer, choices=choices)
        self.assertEqual(candidates(item('choice', 'C', 'ABCD')), (list('ABCD'), 2))
        texts, right = candidates(item('number', '14'))
        self.assertEqual(texts[right], '1')
        self.assertIsNone(candidates(item('text', 'CXJGE')))
        self.assertIsNone(candidates(item('number', '-2')))

    def test_reasoning_stops_before_the_last_answer_line(self):
        self.assertEqual(reasoning('I see 2.\nAnswer: 3\nWait.\n**Answer:** 2'), 'I see 2.\nAnswer: 3\nWait.\n')
        self.assertIsNone(reasoning('The answer is unclear, I ran out of'))

    def test_auc(self):
        self.assertEqual(auc([2, 3], [0, 1]), 1)
        self.assertEqual(auc([1], [1]), .5)
        self.assertIsNone(auc([], [1]))


if __name__ == '__main__':
    unittest.main()
