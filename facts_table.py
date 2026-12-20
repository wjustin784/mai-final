"""Accuracy with and without verified visual facts, on the questions in facts/facts.json.

  python facts_table.py [--facts facts/facts.json] [--errors errors/gemini-decision-2-facts]

Every question was picked because the baseline got it wrong without facts (and Decision called it perception),
so the baseline's accuracy without facts is 0 by construction. If --errors holds Decision judgments of the
wrong answers with facts (classify_errors.py --results results_facts --out ...), their categories are listed.
"""
import argparse
import json
import os
from collections import Counter

from mmdiag.judge import error_key, load_judgments, load_runs
from summarize import mcnemar

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--facts', default=os.path.join(ROOT, 'facts', 'facts.json'))
    ap.add_argument('--results', default=os.path.join(ROOT, 'results'))
    ap.add_argument('--with-facts', default=os.path.join(ROOT, 'results_facts'))
    ap.add_argument('--errors', default=os.path.join(ROOT, 'errors', 'gemini-decision-2-facts'))
    args = ap.parse_args()
    with open(args.facts) as f:
        ids = set(json.load(f))
    judged = load_judgments(args.errors)

    for ds in ['visualpuzzles', 'mathvision']:
        before, after = load_runs(args.results, ds), load_runs(args.with_facts, ds)
        qs = sorted(q for q in ids if q.startswith(ds + '_'))
        if not qs or not after:
            continue
        print(f'\n## {ds} ({len(qs)} questions)\n')
        print('| run | right without facts | right with facts | gained / lost (p) | truncated with facts | '
              'wrong with facts, by category |\n|---|---|---|---|---|---|')
        for tag in after:
            b, a = before[tag], after[tag]
            n0 = sum(b[q]['correct'] for q in qs)
            n1 = sum(a[q]['correct'] for q in qs)
            gained = sum(a[q]['correct'] and not b[q]['correct'] for q in qs)
            lost = sum(b[q]['correct'] and not a[q]['correct'] for q in qs)
            cut = sum(a[q]['truncated'] for q in qs)
            cats = Counter(judged[k]['primary'] for q in qs
                           if not a[q]['correct'] and not a[q]['truncated'] and (k := error_key(a[q])) in judged)
            print(f'| {tag} | {n0}/{len(qs)} | {n1}/{len(qs)} | +{gained} / -{lost} '
                  f'(p={mcnemar(gained, lost):.2g}) | {cut} | '
                  + (', '.join(f'{c} {n}' for c, n in cats.most_common()) or '-') + ' |')


if __name__ == '__main__':
    main()
