"""New figures of report v3, computed from results/, runs_boundary/ and runs_probe/.   python docs/report_v3/make_figures_v3.py"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

import make_figures as mf  # noqa: E402  (shared colours and style)
from analyze_boundary import CONTROLS, DATASETS  # noqa: E402
from analyze_probe import interval, runs_in  # noqa: E402
from summarize import mean  # noqa: E402

NAME = {**mf.NAMES, 'reworded': 'Reworded prompt', 'sample1': 'Sampling 1', 'sample2': 'Sampling 2'}
CTRL = '#a9a9a9'


def save(fig, name):
    os.makedirs(os.path.join(HERE, 'figures'), exist_ok=True)
    fig.savefig(os.path.join(HERE, 'figures', name), bbox_inches='tight', facecolor='white')
    plt.close(fig)


def noise_floor():
    R = {}
    for d in DATASETS:
        for t, rows in {**runs_in(f'results/{d}'), **runs_in(f'runs_boundary/{d}')}.items():
            R.setdefault(t, {}).update(rows)
    ids = sorted(R['baseline'])
    ok = {t: {i: int(R[t][i]['correct']) for i in ids} for t in R}
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.3), gridspec_kw={'width_ratios': [1.25, 1], 'wspace': .42})
    for ax in (a, b):
        ax.grid(False)
        ax.spines['left'].set_visible(False)
        ax.tick_params(length=0)
    order = ['pai', 'vcd', 'vti', *CONTROLS]
    for y, t in enumerate(order):
        y += .5 * (y > 2)
        c = mf.COLOR.get(t, CTRL)
        f = sum(ok[t][i] > ok['baseline'][i] for i in ids)
        k = sum(ok[t][i] < ok['baseline'][i] for i in ids)
        a.barh(y, f, .62, color=c)
        a.barh(y, -k, .62, color=c, alpha=.55)
        a.text(f + 4, y, f, va='center', fontsize=12)
        a.text(-k - 4, y, k, va='center', ha='right', fontsize=12)
        a.text(238, y, f'{f - k:+d}', va='center', ha='right', fontsize=12, fontweight='bold')
        print(t, f, k, sum(ok[t].values()))
    ys = [0, 1, 2, 3.5, 4.5, 5.5]
    a.axvline(0, color=mf.INK2, lw=1)
    a.set_yticks(ys, [NAME[t] for t in order], color=mf.INK)
    a.set_xticks([])
    a.spines['bottom'].set_visible(False)
    a.set_xlim(-200, 240)
    a.set_ylim(6.1, -1.1)
    for x, s, ha in ((-6, 'broken', 'right'), (6, 'fixed', 'left'), (238, 'net', 'right')):
        a.text(x, -.62, s, ha=ha, color=mf.INK2, fontsize=12)
    a.set_title('Answers fixed and broken, 900 questions', loc='left')

    groups = [('All 900', ''), *((n, d + '_') for d, n in mf.DATASETS.items())]
    for g, (_, pre) in enumerate(groups):
        k = [i for i in ids if i.startswith(pre)]
        for j, m in enumerate(('pai', 'vcd', 'vti')):
            d = [100 * (ok[m][i] - mean(ok[c][i] for c in CONTROLS)) for i in k]
            lo, hi = interval(d)
            y = g + (j - 1) * .24
            b.plot([lo, hi], [y, y], color=mf.COLOR[m], lw=2.2, solid_capstyle='round')
            b.plot(mean(d), y, 'o', color=mf.COLOR[m], ms=8, mec='white', mew=1.2, label=NAME[m] if g == 0 else None)
            print(groups[g][0], m, f'{mean(d):+.1f} [{lo:+.1f}, {hi:+.1f}]')
    b.axvline(0, color=mf.INK2, lw=1)
    b.set_yticks(range(4), [g for g, _ in groups], color=mf.INK)
    b.invert_yaxis()
    b.set_xlabel('Points against mean control (95% CI)')
    b.set_title('Accuracy against the controls', loc='left')
    b.legend(loc='upper center', bbox_to_anchor=(.45, -.2), ncol=3)
    save(fig, 'noise_floor.png')


def scenes():
    conds = (('none', 'No text'), ('correct', 'Right text'), ('wrong', 'Wrong text'))
    runs = {c: runs_in(f'runs_probe/scenes_{c}') for c, _ in conds}
    tags = (('baseline', 'Baseline', mf.COLOR['baseline']), ('pai', 'PAI', mf.COLOR['pai']),
            ('pai_attn', 'PAI, attention boost only', '#7fb3ee'), ('pai_cfg', 'PAI, guidance only', '#cfe1f7'),
            ('vcd', 'VCD', mf.COLOR['vcd']))
    fig, (im, ax) = plt.subplots(1, 2, figsize=(14, 4.5), gridspec_kw={'width_ratios': [1, 1.3], 'wspace': .12})
    im.imshow(plt.imread('data/scenes/images/070.png'), extent=(0, 1, 0, 1))
    im.set_xlim(0, 1.85)
    im.set_ylim(-.02, 1.02)
    im.axis('off')
    im.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, ec=mf.AXIS, lw=1))
    im.text(1.05, .97, 'How many yellow\nsquares are in\nthe image?', va='top', fontsize=12, fontweight='bold')
    im.text(1.05, .63, 'No text: image only', va='top', fontsize=11.5)
    im.text(1.05, .50, 'Right text:\n"7 yellow squares\n 1 red star ..."', va='top', fontsize=11.5)
    im.text(1.05, .24, 'Wrong text:\n"9 yellow squares\n 1 red star ..."', va='top', fontsize=11.5)
    for g, (c, _) in enumerate(conds):
        for j, (t, label, col) in enumerate(tags):
            v = 100 * mean(r['correct'] for r in runs[c][t].values())
            x = g + (j - 2) * .165
            ax.bar(x, v, .15, color=col, label=label if g == 0 else None)
            ax.text(x, v + 1.5, f'{v:.0f}', ha='center', fontsize=11)
    ax.set_xticks(range(3), [n for _, n in conds], color=mf.INK, fontsize=14)
    ax.tick_params(length=0)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel('Accuracy (%), 180 scenes')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.09), ncol=3, fontsize=12)
    save(fig, 'scenes.png')


noise_floor()
scenes()
