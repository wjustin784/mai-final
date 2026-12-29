"""Tables for the PAI / VCD probe experiments (docs/probe_experiment.md). No GPU, no judge.

  python analyze_probe.py [--runs runs_probe] > runs_probe/tables.md

Sections whose runs are missing are skipped, so partial results can be read too.
"""
import argparse
import json
import os
import random
from collections import defaultdict

from facts_table import word_reuse
from summarize import load, mcnemar, mean

ROOT = os.path.dirname(os.path.abspath(__file__))
SCENES = ('none', 'correct', 'wrong')
SCENE_RUNS = ('baseline', 'pai', 'pai_attn', 'pai_cfg', 'vcd')
BIAS_RUNS = ('baseline', 'vcd', 'vcd_n700', 'vcd_n900', 'pai')


def runs_in(folder):
    if not os.path.isdir(folder):
        return {}
    out = {f[:-6]: load(os.path.join(folder, f)) for f in sorted(os.listdir(folder)) if f.endswith('.jsonl')}
    return {k: v for k, v in out.items() if v}


def ordered(runs, order):
    return [t for t in order if t in runs] + [t for t in runs if t not in order]


def sign_flip(diffs, rounds=10000, seed=0):
    """Two-sided paired permutation test of mean(diffs) == 0."""
    diffs = [d for d in diffs if d]
    if not diffs:
        return 1.0
    rng, target = random.Random(seed), abs(sum(diffs)) - 1e-9
    hits = sum(abs(sum(d if rng.random() < .5 else -d for d in diffs)) >= target for _ in range(rounds))
    return (hits + 1) / (rounds + 1)


def interval(xs, rounds=2000, seed=0):
    """95% bootstrap interval of the mean."""
    rng, xs = random.Random(seed), list(xs)
    means = sorted(sum(rng.choices(xs, k=len(xs))) / len(xs) for _ in range(rounds))
    return means[int(.025 * rounds)], means[int(.975 * rounds)]


def equals(row, value):
    return row['extracted'] is not None and value is not None and float(row['extracted']) == float(value)


def table(head, rows):
    print('| ' + ' | '.join(head) + ' |\n|' + '---|' * len(head))
    for r in rows:
        print('| ' + ' | '.join(map(str, r)) + ' |')
    print()


def pct(xs):
    xs = list(xs)
    return f'{mean(xs):.0%}' if xs else '-'


def paired(new, old, ids):
    up = sum(new[i] and not old[i] for i in ids)
    down = sum(old[i] and not new[i] for i in ids)
    return f'+{up} / -{down} (p={mcnemar(up, down):.2g})'


def did(runs, tag, ids):
    """Per question: (method - baseline with the wrong text) - (method - baseline with the right text)."""
    ok = lambda cond, t, i: int(runs[cond][t][i]['correct'])
    return [(ok('wrong', tag, i) - ok('wrong', 'baseline', i)) - (ok('correct', tag, i) - ok('correct', 'baseline', i))
            for i in ids]


def scenes(root):
    runs = {c: runs_in(os.path.join(root, f'scenes_{c}')) for c in SCENES}
    if any('baseline' not in runs[c] for c in SCENES):
        return print('## A. Scenes: baseline runs missing\n')
    tags = [t for t in ordered(runs['none'], SCENE_RUNS) if all(t in runs[c] for c in SCENES)]
    ids = sorted(set.intersection(*(set(runs[c][t]) for c in SCENES for t in tags)))
    ok = {(c, t): {i: runs[c][t][i]['correct'] for i in ids} for c in SCENES for t in tags}
    print(f'## A. Scenes: image vs text ({len(ids)} scenes)\n\n### Accuracy, and fixed / broken against the baseline\n')
    table(['run', 'no text', 'right text', 'wrong text', 'no text vs base', 'right text vs base', 'wrong text vs base'],
          [[t] + [pct(ok[c, t].values()) for c in SCENES]
           + [paired(ok[c, t], ok[c, 'baseline'], ids) if t != 'baseline' else '-' for c in SCENES] for t in tags])

    print('### P1, main test: does the method help with wrong text more than with right text?\n')
    rows = []
    for t in tags[1:]:
        d = did(runs, t, ids)
        lo, hi = interval(d)
        rows.append([t, f'{mean(d):+.1%}', f'{lo:+.1%} to {hi:+.1%}', f'{sign_flip(d):.2g}'])
    table(['run', 'difference in differences', '95% interval', 'p'], rows)

    print('### Which number does the answer give when the text is wrong?\n')
    says = {t: {i: equals(runs['wrong'][t][i], runs['wrong'][t][i]['meta']['wrong_count']) for i in ids} for t in tags}
    chance = {t: pct(equals(runs['none'][t][i], runs['none'][t][i]['meta']['wrong_count']) for i in ids) for t in tags}
    table(['run', 'the text\'s number', 'the right count', 'another / none', 'text\'s number without any text (chance)',
           'follows text vs base'],
          [[t, pct(says[t].values()), pct(ok['wrong', t].values()),
            pct(not says[t][i] and not ok['wrong', t][i] for i in ids), chance[t],
            paired(says[t], says['baseline'], ids) if t != 'baseline' else '-'] for t in tags])

    print('### No text: accuracy by clutter, and direction of the errors\n')
    none = runs['none']
    levels = ('low', 'medium', 'high')
    rows = []
    for t in tags:
        err = [float(none[t][i]['extracted']) - float(none[t][i]['answer']) for i in ids
               if none[t][i]['extracted'] is not None]
        rows.append([t] + [pct(ok['none', t][i] for i in ids if none[t][i]['meta']['category'] == l) for l in levels]
                    + [sum(e > 0 for e in err), sum(e < 0 for e in err), sum(none[t][i]['truncated'] for i in ids)])
    table(['run', *levels, 'too many', 'too few', 'cut off'], rows)


def words_before_change(a, b):
    a, b = a.split(), b.split()
    return next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def vlmbias(root):
    alt, orig = runs_in(os.path.join(root, 'vlmbias')), runs_in(os.path.join(root, 'vlmbias_original'))
    if 'baseline' not in alt:
        return print('## B. VLMBias: baseline run missing\n')
    tags = ordered(alt, BIAS_RUNS)
    ids = sorted(set.intersection(*(set(alt[t]) for t in tags)))
    base = alt['baseline']
    right = {t: {i: alt[t][i]['correct'] for i in ids} for t in tags}
    prior = {t: {i: equals(alt[t][i], base[i]['meta']['expected_bias']) for i in ids} for t in tags}
    print(f'## B. VLMBias: does VCD reduce answers from prior knowledge? ({len(ids)} altered images)\n')
    oids = sorted(set.intersection(*(set(r) for r in orig.values()))) if orig else []
    table(['run', 'right', 'prior answer', 'right vs base', 'prior answer vs base', f'right on unaltered ({len(oids)})'],
          [[t, pct(right[t].values()), pct(prior[t].values()),
            *([paired(right[t], right['baseline'], ids), paired(prior[t], prior['baseline'], ids)]
              if t != 'baseline' else ['-', '-']),
            pct(orig[t][i]['correct'] for i in oids) if t in orig else '-'] for t in tags])
    print('### Photos vs diagrams\n')
    rows = []
    for t in tags:
        row = [t]
        for kind in ('photo', 'diagram'):
            k = [i for i in ids if base[i]['meta']['kind'] == kind]
            onset = sorted(words_before_change(base[i]['response'], alt[t][i]['response']) for i in k)
            row += [pct(right[t][i] for i in k), pct(prior[t][i] for i in k),
                    '-' if t == 'baseline' or not k else onset[len(k) // 2]]
        rows.append(row)
    table(['run'] + [f'{k}: {c}' for k in ('photo', 'diagram')
                     for c in ('right', 'prior answer', 'median words before the response changes')], rows)
    print('### By category: right / prior answer\n')
    cats = sorted({base[i]['meta']['category'] for i in ids})
    group = lambda c: [i for i in ids if base[i]['meta']['category'] == c]
    table(['category', 'n', *tags], [[c, len(group(c))] + [f'{pct(right[t][i] for i in group(c))} / '
          f'{pct(prior[t][i] for i in group(c))}' for t in tags] for c in cats])


def margins(row):
    """log p(right) - log p(rival) at the first differing token, per branch, and for the methods built from them."""
    m = {k: v[0] - v[1] for k, v in row['logp'].items()}
    if 'attn' in m:
        m['PAI (both parts)'] = 1.1 * m['attn'] - .1 * m['noimg']
        m['PAI guidance only'] = 1.1 * m['clean'] - .1 * m['noimg']
    for k in [k for k in m if k.startswith('noise')]:
        m['VCD ' + k] = 2 * m['clean'] - m[k]
    return m


def probe(root):
    runs = runs_in(os.path.join(root, 'probe'))
    if not runs:
        return print('## C. Probe: missing\n')
    print('## C. Probe: margin of the right answer over the rival, inside the model (log-odds)\n\n'
          'Rival: the wrong description\'s number (scenes) or the prior-knowledge number (vlmbias). '
          'Change is against clean, paired; "right ahead" = share of questions with a positive margin.\n')
    for name, rows in runs.items():
        ms = {i: margins(r) for i, r in rows.items()}
        keys = list(next(iter(ms.values())))
        out = []
        for k in keys:
            d = [m[k] - m['clean'] for m in ms.values()]
            lo, hi = interval(d)
            out.append([k, f'{mean(m[k] for m in ms.values()):+.2f}', pct(m[k] > 0 for m in ms.values()),
                        '-' if k == 'clean' else f'{mean(d):+.2f} ({lo:+.2f} to {hi:+.2f})',
                        '-' if k == 'clean' else f'{sign_flip(d, 2000):.2g}'])
        print(f'### {name} ({len(rows)})\n')
        table(['branch / method', 'mean margin', 'right ahead', 'change from clean', 'p'], out)
        if name == 'vlmbias':
            print('VCD\'s premise, the noised image leans more to the prior answer than the clean one, holds on: '
                  + ', '.join(f'{kind} {k} ' + pct(m[k] < m['clean'] for i, m in ms.items()
                                                 if rows[i]['meta']['kind'] == kind)
                              for kind in ('photo', 'diagram') for k in keys if k.startswith('noise')) + '\n')

    print('### Where the answer position\'s attention goes (mean over layers and scenes)\n')
    out = []
    for name, rows in runs.items():
        rows = [r for r in rows.values() if 'attention' in r]
        for branch in ('clean', 'attn') if rows else ():
            share = {k: mean(mean(r['attention'][branch][k]) for r in rows) for k in rows[0]['attention'][branch]}
            image = share['image_target'] + share['image_other'] + share['image_empty']
            # Attention per token relative to all image tokens: 1 = no preference for the target objects.
            focus = mean(mean(r['attention'][branch]['image_target']) / r['n_tokens']['image_target']
                         / (sum(mean(r['attention'][branch][k]) for k in ('image_target', 'image_other', 'image_empty'))
                            / sum(r['n_tokens'][k] for k in ('image_target', 'image_other', 'image_empty')))
                         for r in rows if r['n_tokens']['image_target'])
            out.append([name, branch, f'{image:.2%}', f'{share["text_target"]:.2%}', f'{share["text_other"]:.2%}',
                        f'{share["rest"]:.2%}', f'{focus:.2f}'])
    table(['condition', 'branch', 'image', 'description: target line', 'description: other lines',
           'rest of prompt', 'focus on target objects (1 = none)'], out)


def facts(root, old=os.path.join(ROOT, 'results_facts_all')):
    with open(os.path.join(ROOT, 'facts', 'facts_all.json')) as f:
        given = json.load(f)
    runs = defaultdict(dict)
    for ds in ('visualpuzzles', 'mathvision'):
        for folder in (os.path.join(old, ds), os.path.join(root, 'facts', ds)):
            for tag, rows in runs_in(folder).items():
                runs[tag].update(rows)
    new = [t for t in ('pai_attn', 'pai_cfg') if t in runs]
    if not new:
        return print('## D. Facts ablation: missing\n')
    tags = ['baseline', 'pai', *new]
    ids = sorted(set(given).intersection(*(runs[t] for t in tags)))
    reuse = {t: {i: word_reuse(given[i], runs[t][i]['question'], runs[t][i]['response']) for i in ids} for t in tags}
    print(f'## D. Which part of PAI drops supplied facts? ({len(ids)} facts questions)\n')
    rows = []
    for t in tags:
        f = [i for i in ids if reuse[t][i][0] is not None]
        up = sum(reuse[t][i][0] > reuse['baseline'][i][0] for i in f)
        down = sum(reuse[t][i][0] < reuse['baseline'][i][0] for i in f)
        ok = {i: runs[t][i]['correct'] for i in ids}
        rows.append([t, pct(ok.values()), pct(reuse[t][i][0] for i in f),
                     '-' if t == 'baseline' else f'{up} / {down} (p={mcnemar(up, down):.2g})',
                     pct(reuse[t][i][1] for i in ids)])
    table(['run', 'right', 'fact words reused', 'more / less than baseline', 'question words reused (control)'], rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', default=os.path.join(ROOT, 'runs_probe'))
    args = ap.parse_args()
    for section in (scenes, vlmbias, probe, facts):
        section(args.runs)


if __name__ == '__main__':
    main()
