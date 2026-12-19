"""Offline GQA fixtures; no downloads, torch, or GPU required."""
import io
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from mmdiag.data import DATASETS, load_items, subsample
from mmdiag.gqa import question_items
from mmdiag.scoring import score_exact as score


def row(image='123', answer='red', category='attribute', **extra):
    return {'imageId': image, 'question': 'What color is the car?', 'answer': answer,
            'isBalanced': True, 'types': {'semantic': category, 'structural': 'query'},
            'semantic': [{'operation': 'select', 'argument': 'car'},
                         {'operation': 'query', 'argument': 'color'}], **extra}


class GQA(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.env = patch.dict(os.environ, {'GQA_ROOT': str(self.root)})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.rows = {'q1': row(), 'q2': row('456', '2', 'object'),
                     'q3': row('n789', 'yes', 'relation')}
        image = Image.new('RGB', (12, 9), 'red')
        buf = io.BytesIO()
        image.save(buf, format='JPEG')
        self.image = buf.getvalue()

    def questions(self, zipped=False):
        if zipped:
            with zipfile.ZipFile(self.root / 'questions1.2.zip', 'w') as f:
                f.writestr('questions/val_balanced_questions.json', json.dumps(self.rows))
        else:
            (self.root / 'val_balanced_questions.json').write_text(json.dumps(self.rows))

    def images(self, bare=False):
        with zipfile.ZipFile(self.root / 'images.zip', 'w') as f:
            for r in self.rows.values():
                f.writestr(('' if bare else 'images/') + r['imageId'] + '.jpg', self.image)

    def test_registered_and_zip_inputs(self):
        self.assertIn('gqa', DATASETS)
        self.questions(zipped=True)
        self.images()
        items = load_items('gqa', 3, 42)
        self.assertEqual(len(items), 3)
        self.assertTrue(all(it.image.mode == 'RGB' and it.image.size == (12, 9) for it in items))
        byid = {it.id: it for it in items}
        self.assertEqual(byid['gqa_q2'].answer_type, 'number')
        self.assertTrue(score('Answer: 2', byid['gqa_q2'])['correct'])
        self.assertTrue(score('Answer: red', byid['gqa_q1'])['correct'])
        self.assertTrue(score('Answer: Yes', byid['gqa_q3'])['correct'])
        self.assertEqual(byid['gqa_q1'].meta['n_program_steps'], 2)
        self.assertEqual(byid['gqa_q1'].meta['split'], 'val_balanced')
        self.assertEqual(byid['gqa_q1'].options, [])

    def test_bare_zip_members_and_nested_sampling(self):
        self.questions()
        self.images(bare=True)
        small = load_items('gqa', 1, 42)
        large = load_items('gqa', 3, 42)
        self.assertEqual([i.id for i in small], [i.id for i in large[:1]])

    def test_only_selected_images_opened(self):
        self.questions()
        (self.root / 'images').mkdir()
        selected = subsample(question_items(), 1, 42)[0]
        (self.root / 'images' / f'{selected.meta["image_id"]}.jpg').write_bytes(self.image)
        self.assertEqual(load_items('gqa', 1, 42)[0].id, selected.id)
        with self.assertRaises(FileNotFoundError):
            load_items('gqa', 3, 42)

    def test_unbalanced_skipped(self):
        self.rows['q4'] = row('999', isBalanced=False)
        self.questions()
        self.images()
        self.assertEqual(len(load_items('gqa', None, 42)), 3)

    def test_missing_answer_fails(self):
        del self.rows['q1']['answer']
        self.questions()
        self.images()
        with self.assertRaisesRegex(ValueError, 'no answer'):
            load_items('gqa', 1, 42)

    def test_missing_inputs_explained(self):
        with self.assertRaisesRegex(FileNotFoundError, 'docs/gqa.md'):
            load_items('gqa', 1, 42)

    def test_missing_zip_image_explained(self):
        self.questions()
        with zipfile.ZipFile(self.root / 'images.zip', 'w'):
            pass
        with self.assertRaisesRegex(FileNotFoundError, 'not found'):
            load_items('gqa', 1, 42)


class LabelSampling(unittest.TestCase):
    def test_new_dataset_without_results_does_not_shrink_existing_pilot(self):
        from label_errors import pick
        datasets = {'one': None, 'two': None, 'gqa': None}
        errors = {d: {f'{d}_{i}': {'id': f'{d}_{i}'} for i in range(10)}
                  for d in ('one', 'two')}
        with patch('label_errors.DATASETS', datasets), patch(
                'label_errors.errors_to_judge', side_effect=lambda results, d: errors.get(d, {})):
            self.assertEqual(len(pick('unused', 6)), 6)
        with patch('label_errors.errors_to_judge', return_value={}):
            self.assertEqual(pick('unused', 6), [])


if __name__ == '__main__':
    unittest.main()
