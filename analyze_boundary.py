"""Tables for docs/boundary_experiment.md. No GPU, no judge.

  python analyze_boundary.py [--runs runs_boundary] > runs_boundary/tables.md
"""
import argparse
import os
from collections import Counter

from analyze_probe import interval, paired, pct, runs_in, table
from summarize import load, mcnemar, mean

ROOT = os.path.dirname(os.path.abspath(__file__))
DATASETS = ('visualpuzzles', 'doyouseeme', 'mathvision')
METHODS = ('pai', 'vcd')
CONTROLS = ('reworded', 'sample1', 'sample2')


def auc(pos, neg):
    """Chance that a random positive scores above a random negative (ties count half)."""
    if not pos or not neg:
        return None
    return sum((p > n) + .5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def differs(a, b):
    return a['extracted'] != b['extracted']


def gather(results, runs, datasets):
    """{run: {id: row}} over all benchmarks, on the questions that every run has."""
    out = {}
    for d in datasets:
        got = {t: r for t, r in {**runs_in(os.path.join(results, d)), **runs_in(os.path.join(runs, d))}.items()
               if t in ('baseline', *METHODS, *CONTROLS)}
        ids = set.intersection(*(set(r) for r in got.values()))
        for t, r in got.items():
            out.setdefault(t, {}).update({i: r[i] for i in ids})
    common = set.intersection(*(set(r) for r in out.values()))
    return {t: {i: r[i] for i in common} for t, r in out.items()}


def noise_floor(R, controls, title):
    base, ids = R['baseline'], sorted(R['baseline'])
    ok = {t: {i: R[t][i]['correct'] for i in ids} for t in R}
    rows = []
    for t in [t for t in (*METHODS, *controls) if t in R]:
        fixed = sum(ok[t][i] and not ok['baseline'][i] for i in ids)
        broken = sum(ok['baseline'][i] and not ok[t][i] for i in ids)
        moved = [i for i in ids if not ok['baseline'][i] and base[i]['extracted'] is not None
                 and R[t][i]['extracted'] is not None and differs(R[t][i], base[i])]
        rows.append([t, pct(ok[t].values()), pct(differs(R[t][i], base[i]) for i in ids), fixed, broken,
                     f'{fixed - broken:+d}', f'{sum(ok[t][i] for i in moved)}/{len(moved)} '
                     f'({pct(ok[t][i] for i in moved)})', sum(R[t][i]['truncated'] for i in ids)])
    print(f'### {title} ({len(ids)} questions, baseline right on {pct(ok["baseline"].values())})\n')
    table(['run', 'right', 'answer changed', 'fixed', 'broken', 'net', 'wrong answer moved: now right', 'cut off'], rows)
    if controls:
        print('Method against each control on the same questions (method right only / control right only):\n')
        table(['method', *controls], [[m] + [paired(ok[m], ok[c], ids) for c in controls] for m in METHODS])


def stable(R, controls):
    """Questions on which no control changed the answer: flips there are effects of the method, not rerolls."""
    base, ids = R['baseline'], sorted(R['baseline'])
    moves = {i: sum(differs(R[c][i], base[i]) for c in controls) for i in ids}
    ds = lambda i: i.split('_')[0]
    print('## 2. Where do the flips fall? Questions grouped by how many controls changed the answer\n')
    rows = []
    for k in range(len(controls) + 1):
        g = [i for i in ids if moves[i] == k]
        wrong, right = [i for i in g if not base[i]['correct']], [i for i in g if base[i]['correct']]
        rows.append([k, len(g)] + [f'{sum(R[m][i]["correct"] for i in wrong)}/{len(wrong)}, '
                                   f'{sum(not R[m][i]["correct"] for i in right)}/{len(right)}' for m in METHODS])
    table(['controls that changed it', 'n', *(f'{m}: fixed/wrong, broken/right' for m in METHODS)], rows)
    print('### Real effects: flips on stable questions, by category\n')
    calm = [i for i in ids if moves[i] == 0]
    cat = lambda i: f"{ds(i)}: {base[i]['meta']['category']}"
    sizes, rows = Counter(map(cat, calm)), []
    for c in sorted(sizes):
        cells = []
        for m in METHODS:
            f = sum(cat(i) == c and R[m][i]['correct'] and not base[i]['correct'] for i in calm)
            b = sum(cat(i) == c and base[i]['correct'] and not R[m][i]['correct'] for i in calm)
            cells.append((f, b))
        if any(sum(x) for x in cells):
            rows.append([c, sizes[c]] + [f'{f} / {b}' + (f' (p={mcnemar(f, b):.2g})' if f + b > 5 else '') for f, b in cells])
    table(['category', 'stable questions', *(f'{m} fixed / broken' for m in METHODS)], rows)


def signals(R, controls, S):
    ids = sorted(i for i in S if i in R['baseline'] and S[i]['first'])
    base = R['baseline']
    print(f'## 3. The boundary: which wrong answers can be fixed? ({len(ids)} questions with signals)\n')
    match = [S[i]['tokens']['match'] for i in ids if S[i]['tokens']]
    print(f'Check: the model reproduces {pct(match)} of the saved baseline tokens (should be close to 100%).\n')
    push = lambda i: S[i]['first']['clean'] - S[i]['first']['noimg']
    groups = {'leans right, image pushes to right': lambda i: S[i]['first']['clean'] > 0 and push(i) > 0,
              'leans right, image does not push': lambda i: S[i]['first']['clean'] > 0 >= push(i),
              'leans wrong, image pushes to right': lambda i: S[i]['first']['clean'] <= 0 < push(i),
              'leans wrong, image does not push': lambda i: S[i]['first']['clean'] <= 0 and push(i) <= 0}
    tags = [t for t in (*METHODS, *controls) if t in R]
    floor = lambda i: mean(R[c][i]['correct'] for c in controls)
    for start, name in ((False, 'Baseline wrong: share fixed'), (True, 'Baseline right: share broken')):
        rows = []
        for g, test in groups.items():
            k = [i for i in ids if base[i]['correct'] == start and test(i)]
            rows.append([g, len(k)] + [pct(R[t][i]['correct'] != start for i in k) for t in tags])
            if controls and k:
                for m in METHODS:   # paired by question: does the method beat the average control here?
                    d = [int(R[m][i]['correct']) - floor(i) for i in k]
                    lo, hi = interval(d)
                    rows[-1].append(f'{mean(d):+.0%} ({lo:+.0%} to {hi:+.0%})')
            else:
                rows[-1] += ['-'] * len(METHODS)
        print(f'### {name}\n')
        table(['group', 'n', *tags, *(f'{m} right minus controls (95% interval)' for m in METHODS)], rows)

    print('### Which signal predicts a fix? AUC among baseline\'s wrong answers (0.5 = no information)\n')
    near = lambda i: mean(x < .7 for x in S[i]['tokens']['lead']) if S[i]['tokens'] else 0.
    features = {'lean at once (uses the answer)': lambda i: S[i]['first']['clean'],
                'image push (uses the answer)': push,
                'VCD\'s own margin (uses the answer)': lambda i: 2 * S[i]['first']['clean'] - S[i]['first']['noise500'],
                'PAI\'s own margin (uses the answer)': lambda i: 1.1 * S[i]['first']['attn'] - .1 * S[i]['first']['noimg'],
                'near-ties in the response': near,
                'tokens VCD would change': lambda i: len(S[i]['tokens']['vcd']) if S[i]['tokens'] else 0,
                'tokens guidance would change': lambda i: len(S[i]['tokens']['guidance']) if S[i]['tokens'] else 0}
    wrong = [i for i in ids if not base[i]['correct']]
    rows = []
    for name, f in features.items():
        row = [name]
        for t in tags:
            a = auc([f(i) for i in wrong if R[t][i]['correct']], [f(i) for i in wrong if not R[t][i]['correct']])
            row.append('-' if a is None else f'{a:.2f}')
        rows.append(row)
    table(['signal', *tags], rows)

    print('### Does the image still matter when the answer is written?\n')
    both = [i for i in ids if S[i]['after']]
    rows = []
    for d in DATASETS:
        k = [i for i in both if i.startswith(d + '_')]
        if not k:
            continue
        kl = [S[i]['tokens']['kl'] for i in k if S[i]['tokens']]
        part = lambda a, b: mean(mean(x[int(a * len(x)):max(int(b * len(x)), int(a * len(x)) + 1)]) for x in kl) if kl else 0
        flip = lambda s: pct((S[i][s]['clean'] > 0) != (S[i][s]['noimg'] > 0) for i in k)
        rows.append([d, len(k), flip('first'), flip('after'), *(f'{part(a / 4, (a + 1) / 4):.2f}' for a in range(4)),
                     pct(S[i]['first']['clean'] > 0 for i in k), pct(base[i]['correct'] for i in k)])
    table(['benchmark', 'n', 'hiding the image flips the answer: at once', 'after reasoning',
           'image effect per token (KL): 1st quarter', '2nd', '3rd', '4th', 'leans right at once', 'right after reasoning'], rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', default=os.path.join(ROOT, 'runs_boundary'))
    ap.add_argument('--results', default=os.path.join(ROOT, 'results'))
    args = ap.parse_args()
    R = gather(args.results, args.runs, DATASETS)
    controls = [c for c in CONTROLS if c in R]
    print('## 1. Noise floor: do the methods flip answers differently from a harmless change?\n')
    if not controls:
        print('Control runs missing.\n')
    noise_floor(R, controls, 'All three benchmarks')
    for d in DATASETS:
        noise_floor({t: {i: r for i, r in rows.items() if i.startswith(d + '_')} for t, rows in R.items()}, controls, d)
    if controls:
        stable(R, controls)
    S = {}
    for d in DATASETS:
        path = os.path.join(args.runs, 'signals', d + '.jsonl')
        if os.path.exists(path):
            S.update(load(path))
    if S:
        signals(R, controls, S)
    else:
        print('## 3. Signals missing\n')


if __name__ == '__main__':
    main()
