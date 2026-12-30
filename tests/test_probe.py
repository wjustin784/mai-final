"""No GPU needed:  python -m unittest tests.test_probe"""
import os
import unittest

from PIL import Image

from analyze_probe import did, margins, sign_flip
from make_scenes import CLUTTER, SIZE, build
from mmdiag.probe_data import SCENES, load_scenes, scene_items
from probe import cell_regions


class Scenes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenes = load_scenes()

    def test_committed_scenes_match_the_generator(self):
        self.assertEqual(self.scenes, build())

    def test_answers_and_descriptions(self):
        for s in self.scenes:
            targets = [o for o in s['objects'] if o['target']]
            self.assertEqual(len(targets), s['answer'])
            self.assertEqual(len({(o['color'], o['shape']) for o in targets}), 1)
            self.assertEqual(len(s['objects']) - len(targets), CLUTTER[s['clutter']][0])
            self.assertEqual(abs(s['wrong_count'] - s['answer']), 2)
            right, wrong = s['description_correct'], s['description_wrong']
            self.assertEqual(sum(int(l.split()[0]) for l in right), len(s['objects']))
            self.assertEqual([k for k, (a, b) in enumerate(zip(right, wrong)) if a != b], [s['target_line']])
            self.assertEqual(int(right[s['target_line']].split()[0]), s['answer'])
            self.assertEqual(int(wrong[s['target_line']].split()[0]), s['wrong_count'])

    def test_boxes_do_not_overlap_and_images_exist(self):
        for s in self.scenes:
            boxes = [o['box'] for o in s['objects']]
            for i, a in enumerate(boxes):
                self.assertTrue(min(a) >= 0 and max(a) <= SIZE)
                for b in boxes[:i]:
                    self.assertTrue(a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])
            with Image.open(os.path.join(SCENES, s['image'])) as im:
                self.assertEqual(im.size, (SIZE, SIZE))

    def test_conditions_share_ids_and_differ_only_in_text(self):
        none, right, wrong = (scene_items(c) for c in ('none', 'correct', 'wrong'))
        for a, b, c in zip(none, right, wrong):
            self.assertEqual((a.id, a.answer), (b.id, b.answer))
            self.assertEqual((a.id, a.answer), (c.id, c.answer))
            self.assertTrue(b.question.endswith(a.question) and c.question.endswith(a.question))
            self.assertNotEqual(b.question, c.question)

    def test_every_object_covers_visual_tokens(self):
        s = self.scenes[0]
        regions = cell_regions(s['objects'], 24, 24)
        self.assertGreaterEqual(regions.count('image_target'), s['answer'])
        o = next(o for o in s['objects'] if o['target'])
        x, y = (o['box'][0] + o['box'][2]) // 2, (o['box'][1] + o['box'][3]) // 2
        self.assertEqual(regions[y // 28 * 24 + x // 28], 'image_target')


class Analysis(unittest.TestCase):
    def test_did_is_positive_when_a_method_ignores_text(self):
        row = lambda ok: {'a': {'correct': ok}}
        runs = {'correct': {'baseline': row(True), 'pai': row(False)},
                'wrong': {'baseline': row(False), 'pai': row(True)}}
        self.assertEqual(did(runs, 'pai', ['a']), [2])

    def test_sign_flip(self):
        self.assertLess(sign_flip([1] * 20), .001)
        self.assertGreater(sign_flip([1, -1] * 10), .5)
        self.assertEqual(sign_flip([0, 0]), 1.0)

    def test_method_margins(self):
        m = margins({'logp': {'clean': [-1, -2], 'attn': [-1, -3], 'noimg': [-3, -1], 'noise500': [-2, -1]}})
        self.assertAlmostEqual(m['PAI (both parts)'], 1.1 * 2 + .1 * 2)
        self.assertAlmostEqual(m['PAI guidance only'], 1.1 + .1 * 2)
        self.assertAlmostEqual(m['VCD noise500'], 3)


if __name__ == '__main__':
    unittest.main()
