"""Which kinds of question does each method fix or break? Uses the datasets' own question categories; free.

  python flip_table.py [--results results] [--by category|difficulty] [--min-flips 8]

fixed = baseline wrong, method right. broken = baseline right, method wrong. A category the baseline already
answers well can mostly only be broken (and one it answers badly mostly only fixed), so read `base` next to
the counts. p is McNemar, uncorrected: with this many rows a few fall below 0.05 by chance.
"""
import argparse
import os
from collections import defaultdict

from mmdiag.judge import load_runs
from summarize import mcnemar

ROOT = os.path.dirname(os.path.abspath(__file__))


def flips(runs, by):
    """{method: {group: [n, baseline right, fixed, broken]}} on questions both runs answered."""
    base = runs['baseline']
    table = {}
    for method, rows in runs.items():
        if method == 'baseline':
            continue
        groups = defaultdict(lambda: [0, 0, 0, 0])
        for qid, b in base.items():
            if qid not in rows:
                continue
            g = groups[str(b['meta'].get(by))]
            m = rows[qid]['correct']
            g[0] += 1
            g[1] += b['correct']
            g[2] += m and not b['correct']
            g[3] += b['correct'] and not m
        table[method] = dict(groups)
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', default=os.path.join(ROOT, 'results'))
    ap.add_argument('--by', default='category')
    ap.add_argument('--min-flips', type=int, default=0, help='hide rows with fewer fixed+broken than this')
    args = ap.parse_args()
    for dataset in sorted(os.listdir(args.results)):
        if not os.path.isdir(os.path.join(args.results, dataset)):
            continue
        runs = load_runs(args.results, dataset)
        if 'baseline' not in runs or len(runs) < 2:
            continue
        table = flips(runs, args.by)
        methods = list(table)
        groups = sorted({g for t in table.values() for g in t},
                        key=lambda g: -next(iter(table.values())).get(g, [0])[0])
        print(f'\n## {dataset}\n')
        print(f'| {args.by} | n | base right | ' + ' | '.join(f'{m} fixed/broken (p)' for m in methods) + ' |')
        print('|---|---|---|' + '---|' * len(methods))
        for g in groups:
            cells = []
            for m in methods:
                n, right, fixed, broken = table[m].get(g, [0, 0, 0, 0])
                star = '**' if fixed + broken and mcnemar(fixed, broken) < 0.05 else ''
                cells.append(f'{star}+{fixed} / −{broken}{star} ({mcnemar(fixed, broken):.2f})')
            n, right = next(t[g] for t in table.values() if g in t)[:2]
            if max(t.get(g, [0, 0, 0, 0])[2] + t.get(g, [0, 0, 0, 0])[3] for t in table.values()) < args.min_flips:
                continue
            print(f'| {g} | {n} | {right} | ' + ' | '.join(cells) + ' |')
    print('\nfixed = baseline wrong, method right; broken = baseline right, method wrong. '
          'Bold: p < 0.05, uncorrected.')


if __name__ == '__main__':
    main()
