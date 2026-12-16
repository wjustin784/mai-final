"""No GPU needed:  python -m unittest tests.test_cpu -v"""
import math
import unittest
from types import SimpleNamespace as NS

import torch

from mmdiag.data import Item, subsample
from mmdiag.interventions.pai import cfg_combine
from mmdiag.interventions.vcd import contrast, diffuse
from mmdiag.interventions.vti import principal_direction, steer
from mmdiag.scoring import score


def item(answer, kind, choices='', options=()):
    return NS(answer=answer, answer_type=kind, choices=choices, options=list(options))


class Scoring(unittest.TestCase):
    def check(self, text, it, want):
        self.assertEqual(score(text, it)['correct'], want, (text, score(text, it)))

    def test_choice(self):
        it = item('B', 'choice', 'ABCD', ['32', '35', '37', '40'])
        for t in ['Answer: B', '**Answer:** B', '**Answer: (B)**', 'Answer: B. 35', 'Answer: <B>', 'Answer: <B', 'Answer: (b)',
                  'Answer: 35', 'so \\boxed{B}', 'Answer: \\boxed{B}', 'The answer is B.',
                  'Answer: A\nwait\nAnswer: B', 'Answer: Option B', 'B', 'Answer: \\(B\\)',
                  'Thus, the correct answer is:\n\nAnswer: B', 'Final answer:\n\\[\n\\boxed{B}\n\\]',
                  'The correct answer is:\n\n**B**']:
            self.check(t, it, True)
        for t in ['Answer: C', 'Answer: Blue', 'I see A and B shapes but ran out of', 'Answer: 37', '']:
            self.check(t, it, False)

    def test_number(self):
        for t, gold in [('Answer: 4', '4'), ('Answer: Option 3', '3'), ('Answer: 1,680', '1680'),
                        ('Answer: $4.8$ cm', '4.8'), ('Answer: -2', '-2'), ('Answer: x = 5', '5'),
                        ('Answer: 5/2', '2.5'), ('Answer: \\frac{5}{2}', '2.5'), ('Answer: 45°', '45'),
                        ('Answer: 12 cm^2', '12'), ('Answer: <7>', '7')]:
            self.check(t, item(gold, 'number'), True)
        self.check('Answer: 14', item('4', 'number'), False)
        self.check('Answer: none', item('0', 'number'), False)

    def test_text(self):
        for t, gold in [('Answer: No', 'No'), ('Answer: No, they differ', 'No'), ('Answer: W, B', 'WB'),
                        ('Answer: W and B', 'WB'), ('Answer: (3, -4)', '(3,-4)'), ('Answer: T', 'T')]:
            self.check(t, item(gold, 'text'), True)
        self.check('Answer: Yes', item('No', 'text'), False)
        self.check('Answer: BW', item('WB', 'text'), False)


class Sampling(unittest.TestCase):
    def test_nested_deterministic_proportional(self):
        items = [Item(f'{s}{i}', None, '', [], '', 'text', s) for s, n in [('a', 80), ('b', 20)]
                 for i in range(n)]
        ids = lambda n, src=items: [x.id for x in subsample(src, n, 0)]
        self.assertEqual(ids(50), ids(50, items[::-1]))
        self.assertEqual(ids(50)[:20], ids(20))
        self.assertEqual(sum(i.startswith('b') for i in ids(50)), 10)
        self.assertEqual(len(set(ids(None))), 100)


class Math(unittest.TestCase):
    def test_vcd_noise_shared_between_frames(self):
        x = torch.zeros(5, 3 * 2 * 14 * 14)
        y = diffuse(x, 500, 1).view(5, 3, 2, 14, 14)
        self.assertTrue(torch.equal(y[:, :, 0], y[:, :, 1]))
        self.assertGreater(y.std(), 0.1)
        self.assertTrue(torch.equal(diffuse(x, 500, 1), diffuse(x, 500, 1)))
        self.assertFalse(torch.equal(diffuse(x, 500, 1), diffuse(x, 500, 2)))

    def test_contrast(self):
        a, b = torch.tensor([[2., 1., -5.]]), torch.tensor([[2., 0., -9.]])
        out = contrast(a, b, 1.0, 0.1)
        self.assertEqual(out[0, :2].tolist(), [2., 2.])
        self.assertEqual(out[0, 2], -math.inf)          # below the plausibility cutoff
        self.assertEqual(contrast(a, b, 0.0, 0.1).argmax(), a.argmax())

    def test_cfg(self):
        a, b = torch.tensor([[2., 1., -5.]]), torch.tensor([[0., 3., 0.]])
        la, lb = a.log_softmax(-1), b.log_softmax(-1)
        want = 1.1 * la - 0.1 * lb
        self.assertTrue(torch.allclose(cfg_combine(a, b, 1.1, 0.1)[0, :2], want[0, :2], atol=1e-6))
        self.assertTrue(torch.allclose(cfg_combine(a, b, 1.0, 0.1)[0, :2], la[0, :2], atol=1e-6))

    def test_steer(self):
        x, d = torch.randn(2, 3, 8), torch.randn(8)
        y = steer(x, d, 0.9)
        self.assertTrue(torch.allclose(x.norm(dim=-1), y.norm(dim=-1)))
        cos = lambda t: torch.cosine_similarity(t, d.expand_as(t), dim=-1)
        self.assertTrue((cos(y) > cos(x)).all())
        self.assertTrue(torch.allclose(steer(x, d, 0), x, atol=1e-6))

    def test_principal_direction(self):
        d = torch.randn(1, 4, 8)
        out = principal_direction(d * (1 + 0.1 * torch.randn(20, 1, 1)))
        self.assertEqual(out.shape, (4, 8))
        self.assertGreater(abs(torch.cosine_similarity(out.flatten(), d.flatten(), dim=0)), 0.99)


if __name__ == '__main__':
    unittest.main()
