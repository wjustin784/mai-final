"""Frozen GQA review integrity and safe replay; no model, images, or network."""
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from mmdiag.scoring import GQA_SCORING_PROTOCOL, _gqa_judgments, score, score_exact
from rescore_gqa import rescore

ROOT = Path(__file__).resolve().parents[1]


def item(qid='gqa_fixture', question='Where is it?', answer='bottom'):
    return NS(id=qid, question=question, answer=answer, answer_type='text', options=[], choices='')


class CodexScoring(unittest.TestCase):
    def test_complete_saved_review(self):
        data = json.loads((ROOT / 'labels/gqa_codex.json').read_text())
        self.assertEqual(data['protocol'], GQA_SCORING_PROTOCOL)
        self.assertEqual(len({q['id'] for q in data['questions']}), 600)
        counts = dict.fromkeys(('baseline', 'pai', 'vcd', 'vti'), 0)
        for q in data['questions']:
            self.assertEqual(set(q['judgments']), set(counts))
            for method, j in q['judgments'].items():
                self.assertIs(type(j['correct']), bool)
                self.assertEqual(len(j['response_sha256']), 64)
                self.assertIsInstance(j['answer_read'], str)
                counts[method] += j['correct']
        self.assertEqual(counts, dict(zip(counts, (393, 387, 376, 345))))
        initial = {m: sum(q['judgments'][m]['correct'] for q in data['questions'][:300]) for m in counts}
        self.assertEqual(initial, dict(zip(counts, (207, 206, 197, 178))))
        self.assertEqual([b['questions'] for b in data['review_batches']], [300, 300])
        # Building the index also checks duplicate response hashes for conflicts.
        self.assertTrue(_gqa_judgments())

    def test_reviewed_specificity_and_paraphrases(self):
        data = json.loads((ROOT / 'labels/gqa_codex.json').read_text())
        byid = {q['id']: q for q in data['questions']}
        players = byid['gqa_11976556']['judgments']
        self.assertFalse(players['pai']['correct'])  # Players != baseball players
        self.assertTrue(players['vti']['correct'])  # a baseball player, class question
        bottom = byid['gqa_0378301']['judgments']
        self.assertTrue(all(j['correct'] for j in bottom.values()))

    def test_lookup_is_bound_to_full_input(self):
        it = item(); response = 'Answer: at the bottom'
        key = (it.id, it.question, it.answer, hashlib.sha256(response.encode()).hexdigest())
        with patch('mmdiag.scoring._gqa_judgments', return_value={key: {'answer_read': 'at the bottom', 'correct': True}}):
            self.assertTrue(score(response, it)['correct'])
            self.assertIsNone(score(response + '.', it)['correct'])
            self.assertIsNone(score(response, item(answer='top'))['correct'])
            self.assertIsNone(score(response, item(question='What color is it?'))['correct'])
            self.assertIsNone(score(response, item(qid='gqa_other'))['correct'])

    def test_unknown_answers_pending_even_when_literal_match(self):
        out = score('Answer: bottom', item())
        self.assertIsNone(out['correct'])
        self.assertEqual(out['scoring_status'], 'pending')

    def test_other_benchmarks_unchanged(self):
        for dataset in ('mathvision', 'visualpuzzles', 'doyouseeme'):
            for response in ('Answer: bottom', 'Answer: at the bottom', 'unfinished'):
                it = item(qid=dataset + '_fixture')
                self.assertEqual(score(response, it), score_exact(response, it))

    def test_migration_idempotent_and_atomic_on_missing_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'results_trial'; folder = root / 'gqa'; folder.mkdir(parents=True)
            row = dict(id='gqa_fixture', dataset='gqa', method='baseline', question='Where is it?',
                       answer='bottom', answer_type='text', options=[], response='Answer: bottom', correct=False)
            path = folder / 'baseline.jsonl'; original = json.dumps(row) + '\n'; path.write_text(original)
            cfg = folder / 'baseline.config.json'; cfg.write_text('{"method":"baseline"}')
            other = root / 'mathvision'; other.mkdir(); (other / 'baseline.jsonl').write_text('KEEP')
            with self.assertRaisesRegex(ValueError, 'review missing'): rescore(root)
            self.assertEqual(path.read_text(), original)
            self.assertFalse(root.with_name('results_trial_original').exists())
            verdict = dict(correct=True, extracted='bottom', extract_method='codex_review',
                           scoring_protocol=GQA_SCORING_PROTOCOL, scoring_status='reviewed')
            with patch('rescore_gqa.score', return_value=verdict), contextlib.redirect_stdout(io.StringIO()):
                rescore(root); first = path.read_bytes(); rescore(root)
            self.assertEqual(first, path.read_bytes())
            self.assertEqual((root.with_name('results_trial_original') / 'gqa/baseline.jsonl').read_text(), original)
            self.assertEqual((other / 'baseline.jsonl').read_text(), 'KEEP')
            self.assertTrue(json.loads(first)['correct'])

    def test_pending_not_queued_as_errors_or_flips(self):
        from mmdiag.judge import errors_to_judge, flips_to_judge
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'gqa'; folder.mkdir()
            row = dict(id='gqa_fixture', dataset='gqa', correct=None, truncated=False,
                       question='q', answer='yes', response='response', options=[], extracted='yes')
            for method, correct in [('baseline', True), ('pai', None)]:
                (folder / f'{method}.jsonl').write_text(json.dumps({**row, 'correct': correct}) + '\n')
            self.assertEqual(errors_to_judge(tmp, 'gqa'), {})
            self.assertEqual(flips_to_judge(tmp, 'gqa'), {})

    def test_pending_excluded_from_summary(self):
        from summarize import main
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'gqa'; folder.mkdir()
            rows = [dict(id=str(i), correct=c, answer='yes', meta={'category': 'cat'},
                         extracted='yes', truncated=False, n_tokens=1, sec=1)
                    for i, c in enumerate((True, None))]
            for method in ('baseline', 'pai'):
                (folder / f'{method}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            out = io.StringIO()
            with patch('sys.argv', ['summarize.py', '--results', tmp, '--by', 'category']), contextlib.redirect_stdout(out): main()
            self.assertIn('pending Codex review', out.getvalue())
            self.assertIn('| baseline | 1 | 100.0%', out.getvalue())
            self.assertIn('| pai | 1 | 100.0% | 0 | 0', out.getvalue())


if __name__ == '__main__':
    unittest.main()
