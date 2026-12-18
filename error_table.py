"""Which kinds of errors does each method fix, and which does it introduce?

  python error_table.py [--high-confidence]

Reads results/ and the judgments classify_errors.py wrote to errors/<model>/.
With more than one judge there, pick one with --errors errors/<model>.
"""
import argparse
import os
from glob import glob
from collections import Counter

from mmdiag.data import DATASETS
from mmdiag.judge import LABELS, error_key, load_judgments, load_runs
from summarize import mcnemar

ROOT = os.path.dirname(os.path.abspath(__file__))
CUT_OFF = 'cut_off'          # wrong because the answer hit the token limit; never sent to the judge
COLUMNS = LABELS + [CUT_OFF]


def label(row, judgments, trusted_only=False):
    """Error class of an answer; None if it is right, '?' if it has no (trusted) judgment."""
    if row['correct']:
        return None
    if row['truncated']:
        return CUT_OFF
    j = judgments.get(error_key(row))
    if j is None or trusted_only and not (j.get('reference_verified') and j['confidence'] == 'high'):
        return '?'
    return j['primary']


def compare(base, method):
    """Per class: (errors in baseline, of those fixed, errors newly introduced, errors in method, p).

    Both arguments map id -> label. p is McNemar on "has this class of error", paired by question.
    """
    ids = [i for i in base if i in method and '?' not in (base[i], method[i])]
    out = {}
    for c in COLUMNS:
        before, after = [i for i in ids if base[i] == c], [i for i in ids if method[i] == c]
        out[c] = (len(before), sum(method[i] is None for i in before), sum(base[i] is None for i in after),
                  len(after), mcnemar(len(set(before) - set(after)), len(set(after) - set(before))))
    return len(ids), out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', default=os.path.join(ROOT, 'results'))
    ap.add_argument('--errors', help='folder of one judge, e.g. errors/claude-opus-5-5')
    ap.add_argument('--high-confidence', action='store_true',
                    help='drop errors where the judge was unsure or could not verify the reference answer')
    args = ap.parse_args()
    if not args.errors:
        judges = sorted(glob(os.path.join(ROOT, 'errors', '*', 'judgments.jsonl')))
        if len(judges) != 1:
            ap.error('pick a judge with --errors: ' + (', '.join(os.path.dirname(j) for j in judges) or
                                                        'none yet, run classify_errors.py first'))
        args.errors = os.path.dirname(judges[0])
    print(f'Judge: {args.errors}')
    judgments = load_judgments(args.errors)
    if not judgments:
        ap.error(f'no judgments in {args.errors}; run classify_errors.py first')

    for dataset in DATASETS:
        runs = load_runs(args.results, dataset)
        labels = {m: {i: label(r, judgments, args.high_confidence) for i, r in rows.items()}
                  for m, rows in runs.items()}
        if 'baseline' not in labels:
            continue
        print(f'\n## {dataset}\n\nErrors per class\n\n| method | ' + ' | '.join(COLUMNS) + ' | not judged |')
        print('|---' * (len(COLUMNS) + 2) + '|')
        for m, by_id in labels.items():
            c = Counter(by_id.values())
            print(f'| {m} | ' + ' | '.join(str(c[k]) for k in COLUMNS) + f" | {c['?']} |")
        print('\nAgainst the baseline, on questions where both answers are right or judged\n\n'
              '| method (questions) | class | baseline errors | fixed | introduced | method errors | p |\n'
              '|---|---|---|---|---|---|---|')
        for m in list(labels)[1:]:
            n, table = compare(labels['baseline'], labels[m])
            for c, (before, fixed, introduced, after, p) in table.items():
                if before or after:
                    rate = f' ({fixed / before:.0%})' if before else ''
                    print(f'| {m} ({n}) | {c} | {before} | {fixed}{rate} | {introduced} | {after} | {p:.3f} |')
    print('\nfixed = baseline made this error, method is right. introduced = baseline is right, method makes it.'
          '\np is uncorrected; with this many rows, some fall below 0.05 by chance.')


if __name__ == '__main__':
    main()
