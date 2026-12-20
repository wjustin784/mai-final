"""Error classification, no network or GPU:  python -m unittest tests.test_judge -v"""
import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from types import SimpleNamespace as NS

import classify_errors
from error_table import compare, label
from label_errors import kappa
from mmdiag.judge import SCHEMA, build_params, correct_to_judge, error_key, errors_to_judge, load_judgments

VERDICT_FIELDS = SCHEMA['required']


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
            self.assertEqual(sorted(r['id'] for r in correct_to_judge(tmp, 'd').values()), ['2', '3'])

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


def api_error(code, text):
    from google.genai import errors
    return errors.APIError(code, {'error': {'code': code, 'message': text, 'status': 'X'}})


class FakeGemini:
    """generate_content and decisions.create that replay `script`: an exception or 'ok' per call."""
    def __init__(self, script, verdict=VERDICT):
        self.script, self.verdict, self.calls = list(script), verdict, []
        self.models, self.decisions = NS(generate_content=self.generate), NS(create=self.decide)

    def step(self, kwargs):
        self.calls.append(kwargs)
        step = self.script.pop(0) if self.script else 'ok'
        if isinstance(step, Exception):
            raise step
        return step

    def generate(self, **kwargs):
        step = self.step(kwargs)
        return NS(candidates=[NS(finish_reason=NS(name='MAX_TOKENS' if step == 'cut' else 'STOP'))],
                  text=json.dumps(self.verdict), usage_metadata=NS(
                      prompt_token_count=100, candidates_token_count=20, thoughts_token_count=30))

    def decide(self, **kwargs):
        self.step(kwargs)
        return NS(prompt_feedback=None, usage=NS(total_input_tokens=90), answers={'primary': NS(
            choice='reasoning', confidence=0.6, probabilities={'reasoning': 0.6, 'perception': 0.4})})


@unittest.skipUnless(importlib.util.find_spec('google.genai'), 'google-genai not installed')
class Gemini(unittest.TestCase):
    def run_judge(self, model, script, verdict=VERDICT):
        from mmdiag.gemini import judge_all
        fake, saved, waits = FakeGemini(script, verdict), [], []
        jobs = [(f'k{i}', {'dataset': 'd', 'id': str(i)}, row(str(i)), 'aW1n') for i in range(3)]
        failures = judge_all(model, 'high', jobs, saved.append, rpm=0, client=fake, sleep=waits.append)
        return fake, saved, failures, waits

    def test_llm_retries_and_reports(self):
        fake, saved, failures, waits = self.run_judge('gemini-4-hydrogen', [
            api_error(429, 'quota per minute; retryDelay: 7s'), 'ok', 'cut', api_error(400, 'bad image')])
        self.assertEqual([j['key'] for j in saved], ['k0'])
        self.assertEqual(saved[0]['usage'], {'input': 100, 'output': 50})
        self.assertIn('MAX_TOKENS', failures['k1'])
        self.assertIn('400', failures['k2'])
        self.assertIn(8, waits)
        from google.genai import types
        config = fake.calls[0]['config']
        self.assertIsInstance(config, types.GenerateContentConfig)
        self.assertEqual(config.response_json_schema['required'], VERDICT_FIELDS)
        self.assertNotIn('pai', json.dumps([str(p) for p in fake.calls[0]['contents']]).lower())

    def test_daily_limit_stops(self):
        from mmdiag.gemini import DailyLimit
        with self.assertRaises(DailyLimit):
            self.run_judge('gemini-4-hydrogen', ['ok', api_error(429, 'GenerateRequestsPerDayPerProject')])

    def test_bad_category_is_a_failure(self):
        _, saved, failures, _ = self.run_judge('gemini-4-hydrogen', [], {**VERDICT, 'primary': 'vision'})
        self.assertEqual((saved, len(failures)), ([], 3))

    def test_decision_model(self):
        from google.genai._gaos.types.decisions.choicequestion import ChoiceQuestion
        fake, saved, failures, _ = self.run_judge('gemini-decision-2', [])
        self.assertEqual((len(saved), failures), (3, {}))
        self.assertEqual((saved[0]['primary'], saved[0]['confidence']), ('reasoning', 'medium'))
        self.assertIsNone(saved[0]['reference_verified'])
        sent = fake.calls[0]
        ChoiceQuestion(**sent['questions']['primary'])          # validated by the SDK's own type
        self.assertEqual([part['type'] for part in sent['input']], ['image', 'text'])

    def test_decision_on_right_answers(self):
        from google.genai._gaos.types.decisions.choicequestion import ChoiceQuestion
        from mmdiag.gemini import judge_all
        fake, saved = FakeGemini([]), []
        judge_all('gemini-decision-2', None, [('k', {}, row('1', correct=True), 'aW1n')], saved.append, rpm=0,
                  client=fake, sleep=lambda s: None, correct=True)
        question = fake.calls[0]['questions']['primary']
        ChoiceQuestion(**question)
        self.assertIn('sound', question['criteria'])
        self.assertIn('matches the reference', question['instructions'])
        with self.assertRaises(ValueError):
            judge_all('gemini-4-hydrogen', 'high', [], saved.append, rpm=0, client=fake, correct=True)

    def test_decision_sees_the_given_facts(self):
        from google.genai._gaos.types.decisions.choicequestion import ChoiceQuestion
        from mmdiag.gemini import judge_all
        fake, saved = FakeGemini([]), []
        judge_all('gemini-decision-2', None, [('k', {}, row('1'), 'aW1n')], saved.append, rpm=0,
                  client=fake, sleep=lambda s: None, facts={'1': ['There are 12 vertices.']})
        sent = fake.calls[0]
        ChoiceQuestion(**sent['questions']['primary'])
        self.assertIn('<verified_facts>\n- There are 12 vertices.', sent['input'][1]['text'])
        self.assertIn('contradicts the verified facts', sent['questions']['primary']['criteria']['evidence_utilization'])
        self.assertEqual(len(saved), 1)
        with self.assertRaises(ValueError):
            judge_all('gemini-decision-2', None, [], saved.append, rpm=0, client=fake, correct=True, facts={'1': []})


if __name__ == '__main__':
    unittest.main()
