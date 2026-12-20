"""Of the right answers, how many were reached soundly? Needs `classify_errors.py --correct --submit` first.

  python correct_table.py [--correct errors/gemini-decision-2-correct] [--flips errors/flips-claude-opus-5-5]

Prints, per dataset and run, the right answers by verdict ('sound', or the mistake they were right despite);
then sound-right answers of each method against the baseline with McNemar p; then agreement with Claude's
right_is_sound on the flips, where both judged the same response.
"""
import argparse
import os
from collections import Counter

from mmdiag.judge import LABELS, error_key, flips_to_judge, load_judgments, load_runs
from summarize import mcnemar

ROOT = os.path.dirname(os.path.abspath(__file__))
COLUMNS = ['sound'] + LABELS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', default=os.path.join(ROOT, 'results'))
    ap.add_argument('--correct', default=os.path.join(ROOT, 'errors', 'gemini-decision-2-correct'))
    ap.add_argument('--flips', default=os.path.join(ROOT, 'errors', 'flips-claude-opus-5-5'))
    ap.add_argument('--dataset', nargs='+', default=['visualpuzzles', 'doyouseeme', 'mathvision'])
    args = ap.parse_args()
    verdicts = load_judgments(args.correct)

    def verdict(row):
        if not row['correct'] or row['truncated']:
            return None
        return verdicts[error_key(row)]['primary']

    for ds in args.dataset:
        runs = load_runs(args.results, ds)
        print(f'\n## {ds}\n\n| run | right | ' + ' | '.join(COLUMNS) + ' | sound % |\n|' + '---|' * (len(COLUMNS) + 3))
        for tag, rows in runs.items():
            c = Counter(v for v in map(verdict, rows.values()) if v)
            n = sum(c.values())
            print(f'| {tag} | {n} | ' + ' | '.join(str(c[k]) for k in COLUMNS) + f' | {c["sound"] / n:.0%} |')
        base = runs['baseline']
        print('\nsound-right vs baseline (gained / lost, McNemar p):')
        for tag, rows in runs.items():
            if tag == 'baseline':
                continue
            ok = lambda r: verdict(r) == 'sound'   # noqa: E731
            gained = sum(ok(rows[q]) and not ok(b) for q, b in base.items() if q in rows)
            lost = sum(ok(b) and not ok(rows[q]) for q, b in base.items() if q in rows)
            print(f'  {tag:6s} +{gained} / -{lost}   p={mcnemar(gained, lost):.3g}')

    flips = load_judgments(args.flips)
    pairs = [(flips[k]['right_is_sound'], verdicts[error_key(f['right'])])
             for ds in args.dataset for k, f in flips_to_judge(args.results, ds).items()
             if k in flips and not f['right']['truncated'] and error_key(f['right']) in verdicts]
    if pairs:
        for name, subset in [('all', pairs), ('Decision confidence high', [p for p in pairs if p[1]['confidence'] == 'high'])]:
            agree = sum(c == (d['primary'] == 'sound') for c, d in subset)
            print(f'\nAgreement with Claude on flips ({name}): {agree}/{len(subset)} = {agree / len(subset):.0%}')


if __name__ == '__main__':
    main()
