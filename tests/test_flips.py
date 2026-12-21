"""Flip judge, visual facts and their review, no network or GPU:  python -m unittest tests.test_flips -v"""
import contextlib
import io
import json
import os
import tempfile
import unittest

import flip_judge
from mmdiag.data import Item
from mmdiag.judge import build_flip_params, flip_text, flips_to_judge
from review_facts import merge


def row(i, correct, response='r', truncated=False, cat='c'):
    return {'dataset': 'd', 'id': i, 'question': 'q?', 'options': ['x', 'y'], 'answer': 'A',
            'extracted': 'A' if correct else 'B', 'response': response, 'correct': correct,
            'truncated': truncated, 'meta': {'category': cat}}


def write_runs(tmp, runs):
    os.makedirs(f'{tmp}/d')
    for tag, rows in runs.items():
        with open(f'{tmp}/d/{tag}.jsonl', 'w') as f:
            f.writelines(json.dumps(r) + '\n' for r in rows)


class Flips(unittest.TestCase):
    def test_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_runs(tmp, {
                'baseline': [row('1', False), row('2', True), row('3', False), row('4', True), row('5', True)],
                'pai': [row('1', True), row('2', False), row('3', False), row('4', True),
                        row('5', False, truncated=True)]})
            got = {(f['id'], f['direction']) for f in flips_to_judge(tmp, 'd').values()}
            self.assertEqual(got, {('1', 'fixed'), ('2', 'broken')})   # 5: the wrong side was cut off

    def test_blind_to_method_and_direction(self):
        f = {'dataset': 'd', 'id': '1', 'method': 'SECRETM', 'direction': 'SECRETD',
             'right': row('1', True, 'RIGHT'), 'wrong': row('1', False, 'WRONG')}
        orders = set()
        for key in ('0' * 32, 'f' * 32):
            text = json.dumps(build_flip_params(key, f, 'img', 'm', 'high'))
            self.assertNotIn('SECRET', text)
            body = flip_text(key, f)
            orders.add(body.index('RIGHT') < body.index('WRONG'))
            self.assertIn('verdict="did NOT reach the reference answer">\nWRONG', body)
        self.assertEqual(orders, {True, False})

    def test_pilot_spreads_over_cells(self):
        todo = {f'{c}{i}': {'dataset': c, 'method': 'm', 'direction': 'fixed'} for c in 'ab' for i in range(10)}
        picked = flip_judge.pilot(todo, 4)
        self.assertEqual(sorted(k[0] for k in picked), ['a', 'a', 'b', 'b'])


class Facts(unittest.TestCase):
    def test_prompt_unchanged_without_facts(self):
        from mmdiag.model import FACTS_HEADER, build_question
        it = Item('1', None, 'How many?', ['one', 'two'], 'A', 'choice', 's', choices='AB')
        plain = build_question(it, 'cot')
        self.assertEqual(build_question(it, 'cot', None), plain)
        self.assertEqual(build_question(it, 'cot', []), plain)
        with_facts = build_question(it, 'cot', ['There are two dots.'])
        self.assertTrue(with_facts.startswith(FACTS_HEADER + '\n- There are two dots.\n\n'))
        self.assertTrue(with_facts.endswith(plain))

    def test_merge_keeps_only_both_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            draft = {q: {'dataset': 'd', 'facts': [f'f{q}'], 'sufficient': True, 'uncertain': []} for q in 'abcd'}
            a = {'a': {'verdict': 'ok', 'facts': ['edited']}, 'b': {'verdict': 'ok'}, 'c': {'verdict': 'leak'}}
            b = {'a': {'verdict': 'ok'}, 'b': {'verdict': 'ok'}, 'c': {'verdict': 'ok'}, 'd': {'verdict': 'ok'}}
            for name, value in (('draft', draft), ('a', a), ('b', b)):
                with open(f'{tmp}/{name}.json', 'w') as f:
                    json.dump(value, f)
            with contextlib.redirect_stdout(io.StringIO()) as log:
                merge(f'{tmp}/a.json', f'{tmp}/b.json', f'{tmp}/draft.json', f'{tmp}/out.json')
            with open(f'{tmp}/out.json') as f:
                self.assertEqual(json.load(f), {'a': ['edited'], 'b': ['fb']})
            self.assertIn('a: the two edited texts differ', log.getvalue())

    def test_split_review(self):
        from review_facts import assign
        ids = [f'mv_{i}' for i in range(10)] + [f'vp_{i}' for i in range(6)]
        parts = assign(ids, overlap=4)
        both = set(parts['A']) & set(parts['B'])
        self.assertEqual(len(both), 4)
        self.assertEqual({q.split('_')[0] for q in both}, {'mv', 'vp'})
        self.assertEqual(set(parts['A']) | set(parts['B']), set(ids))
        self.assertEqual((len(parts['A']), len(parts['B'])), (10, 10))
        with tempfile.TemporaryDirectory() as tmp:
            draft = {q: {'dataset': 'd', 'facts': [f'f{q}'], 'sufficient': True, 'uncertain': []} for q in 'abcd'}
            who = {'A': ['a', 'c'], 'B': ['b', 'c', 'd']}
            a = {'a': {'verdict': 'ok'}, 'c': {'verdict': 'ok'}}
            b = {'b': {'verdict': 'leak'}, 'c': {'verdict': 'wrong'}, 'd': {'verdict': 'ok', 'facts': ['new']}}
            for name, value in (('draft', draft), ('a', a), ('b', b), ('who', who)):
                with open(f'{tmp}/{name}.json', 'w') as f:
                    json.dump(value, f)
            with contextlib.redirect_stdout(io.StringIO()):
                merge(f'{tmp}/a.json', f'{tmp}/b.json', f'{tmp}/draft.json', f'{tmp}/out.json', f'{tmp}/who.json')
            with open(f'{tmp}/out.json') as f:
                self.assertEqual(json.load(f), {'a': ['fa'], 'd': ['new']})


if __name__ == '__main__':
    unittest.main()
