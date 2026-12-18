"""Error classification, no network or GPU:  python -m unittest tests.test_judge -v"""
import contextlib
import io
import json
import os
import tempfile
import unittest
from types import SimpleNamespace as NS

import classify_errors
from error_table import compare, label
from label_errors import kappa
from mmdiag.judge import build_params, error_key, errors_to_judge, load_judgments


def row(i, correct=False, truncated=False, response='r', **kw):
    return {'dataset': 'd', 'id': i, 'question': 'q?', 'options': ['x', 'y'], 'answer': 'A', 'extracted': 'B',
            'response': response, 'correct': correct, 'truncated': truncated, 'method': 'pai', 'tag': 'pai', **kw}


VERDICT = {'why_reference_is_correct': '', 'reference_verified': True, 'first_mistake_quote': '',
           'explanation': '', 'primary': 'perception', 'also_present': [], 'confidence': 'high'}


class FakeBatches:
    """Answers every request, except that `fail` keys come back with the given stop_reason."""
    def __init__(self, fail=()):
        self.sent, self.fail, self.messages = {}, dict(fail), NS(batches=self)

    def create(self, requests):
        self.sent[f'b{len(self.sent)}'] = requests
        return NS(id=f'b{len(self.sent) - 1}')

    def retrieve(self, batch_id):
        return NS(processing_status='ended')

    def results(self, batch_id):
        for r in reversed(self.sent[batch_id]):
            yield NS(custom_id=r['custom_id'], result=NS(type='succeeded', message=NS(
                stop_reason=self.fail.get(r['custom_id'], 'end_turn'), usage=NS(input_tokens=10, output_tokens=5),
                content=[NS(type='thinking'), NS(type='text', text=json.dumps(VERDICT))])))


class Judge(unittest.TestCase):
    def test_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(f'{tmp}/d')
            for tag, rows in {'baseline': [row('1'), row('2', correct=True), row('3', truncated=True)],
                              'pai': [row('1'), row('2', response='new'), row('3', correct=True)]}.items():
                with open(f'{tmp}/d/{tag}.jsonl', 'w') as f:
                    f.writelines(json.dumps(r) + '\n' for r in rows)
            got = errors_to_judge(tmp, 'd')
            self.assertEqual(sorted((r['id'], r['response']) for r in got.values()), [('1', 'r'), ('2', 'new')])
            self.assertEqual([r['id'] for r in errors_to_judge(tmp, 'd', 1).values()], ['1'])

    def test_judge_is_blind_to_method(self):
        sent = json.dumps(build_params(row('1', tag='SECRET', method='SECRET'), 'img', 'm', 'high'))
        self.assertNotIn('SECRET', sent)
        self.assertIn('(B) y', sent)

    def test_submit_collect_and_retry(self):
        rows = {error_key(r): r for r in (row('1'), row('2'), row('3'))}
        bad = error_key(row('2'))
        api = FakeBatches({bad: 'refusal'})
        old = classify_errors.load_items, classify_errors.encode_image, classify_errors.MAX_REQUESTS
        classify_errors.load_items = lambda d: [NS(id=i, image=None) for i in '123']
        classify_errors.encode_image, classify_errors.MAX_REQUESTS = (lambda image: 'img'), 2
        try:
            with tempfile.TemporaryDirectory() as out, contextlib.redirect_stdout(io.StringIO()) as log:
                classify_errors.submit(api, out, {'d': rows}, 'm', 'high')
                self.assertEqual([len(b) for b in api.sent.values()], [2, 1])
                # A new process only has the files in `out`.
                classify_errors.collect(api, out, 0)
                self.assertEqual(set(load_judgments(out)), set(rows) - {bad})
                self.assertIn('refusal', log.getvalue())
                api.fail = {}
                classify_errors.submit(api, out, {'d': {bad: rows[bad]}}, 'm', 'high')
                classify_errors.collect(api, out, 0)
                classify_errors.collect(api, out, 0)
                self.assertEqual(set(load_judgments(out)), set(rows))
                with open(f'{out}/judgments.jsonl') as f:
                    self.assertEqual(len(f.readlines()), 3)
        finally:
            classify_errors.load_items, classify_errors.encode_image, classify_errors.MAX_REQUESTS = old

    def test_labels_and_comparison(self):
        judged = {error_key(row('1')): {**VERDICT, 'confidence': 'low'}}
        self.assertEqual(label(row('1'), judged), 'perception')
        self.assertEqual(label(row('1'), judged, trusted_only=True), '?')
        self.assertEqual(label(row('9'), judged), '?')
        self.assertEqual(label(row('1', truncated=True), judged), 'cut_off')
        self.assertIsNone(label(row('1', correct=True), judged))
        base = {'1': 'perception', '2': 'perception', '3': None, '4': 'reasoning', '5': '?'}
        new = {'1': None, '2': 'reasoning', '3': 'reasoning', '4': 'reasoning', '5': None}
        n, table = compare(base, new)
        self.assertEqual(n, 4)
        self.assertEqual(table['perception'][:4], (2, 1, 0, 0))
        self.assertEqual(table['reasoning'][:4], (1, 0, 1, 3))

    def test_kappa(self):
        self.assertEqual(kappa(list('aabb'), list('aabb')), (1, 1))
        self.assertEqual(kappa(list('aabb'), list('abab')), (0.5, 0))


if __name__ == '__main__':
    unittest.main()
