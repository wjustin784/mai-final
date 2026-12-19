"""Accuracy per dataset x method, plus fixed/broken counts against the baseline on shared items.

  python summarize.py [--results results] [--by category|difficulty]
"""
import argparse
import glob
import json
import os
from collections import Counter, defaultdict
from math import comb


def load(path):
    with open(path) as f:
        return {r['id']: r for r in map(json.loads, f)}


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float('nan')


def mcnemar(fixed, broken):
    """Exact two-sided p-value: could this fixed/broken split be a coin flip?"""
    n = fixed + broken
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(fixed, broken) + 1)) / 2 ** n)


def majority_rate(rows):
    """Accuracy of guessing the most common gold answer of the other items in the same category."""
    groups = defaultdict(Counter)
    for r in rows:
        groups[r['meta']['category']][r['answer']] += 1
    hits = 0
    for r in rows:
        others = groups[r['meta']['category']].copy()
        others[r['answer']] -= 1
        best = max(others.values())
        if best > 0:
            tied = [a for a, n in others.items() if n == best]
            hits += (r['answer'] in tied) / len(tied)
    return hits / len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results'))
    ap.add_argument('--by', choices=['category', 'difficulty'])
    args = ap.parse_args()

    for folder in sorted(glob.glob(os.path.join(args.results, '*/'))):
        runs = {os.path.basename(p)[:-6]: load(p) for p in glob.glob(os.path.join(folder, '*.jsonl'))}
        runs = {k: v for k, v in sorted(runs.items(), key=lambda kv: (kv[0] != 'baseline', kv[0])) if v}
        if not runs:
            continue
        base = runs.get('baseline')
        print(f'\n## {os.path.basename(folder[:-1])}  '
              f'(majority-answer guess: {majority_rate(list(next(iter(runs.values())).values())):.1%})')
        print('| method | n | acc | fixed | broken | net | p | unparsed | truncated | tokens | sec/item |')
        print('|---|---|---|---|---|---|---|---|---|---|---|')
        for name, run in runs.items():
            rows = [r for r in run.values() if r['correct'] is not None]
            pending = len(run) - len(rows)
            if pending:
                print(f'{name}: {pending} responses pending Codex review (excluded from accuracy/pairs)')
            fixed = broken = net = p = '-'
            if base and name != 'baseline':
                shared = {i for i in run.keys() & base.keys()
                          if run[i]['correct'] is not None and base[i]['correct'] is not None}
                fixed = sum(run[i]['correct'] and not base[i]['correct'] for i in shared)
                broken = sum(base[i]['correct'] and not run[i]['correct'] for i in shared)
                net = f'{fixed - broken:+d}'
                p = f'{mcnemar(fixed, broken):.3f}'
                if shared != base.keys() or shared != run.keys():
                    net += f' (on {len(shared)} shared)'
            print(f"| {name} | {len(rows)} | {mean(r['correct'] for r in rows):.1%} | {fixed} | {broken} "
                  f"| {net} | {p} | {mean(r['extracted'] is None for r in rows):.1%} "
                  f"| {mean(r['truncated'] for r in rows):.1%} | {mean(r['n_tokens'] for r in rows):.0f} "
                  f"| {mean(r['sec'] for r in rows):.1f} |")
        if args.by:
            keys = sorted({str(r['meta'][args.by]) for run in runs.values() for r in run.values()})
            print(f'\n| {args.by} | ' + ' | '.join(runs) + ' |\n|' + '---|' * (len(runs) + 1))
            for k in keys:
                cells = []
                for run in runs.values():
                    g = [r['correct'] for r in run.values() if str(r['meta'][args.by]) == k and r['correct'] is not None]
                    cells.append(f'{mean(g):.1%} ({len(g)})' if g else '-')
                print(f'| {k} | ' + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()
