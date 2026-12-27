"""Figures for the report and slides, from the result and judgment files in this repo.

  python make_figures.py            # writes docs/figures/*.png

Needs matplotlib (and Pillow, used by mmdiag.judge). Every number is computed here from results/,
results_facts_all/ and errors/; nothing is typed in by hand.
"""
import json
import os
from collections import Counter

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from mmdiag.judge import error_key, flips_to_judge, load_judgments, load_runs  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, 'docs', 'figures')
DATASETS = {'visualpuzzles': 'VisualPuzzles', 'doyouseeme': 'Do-You-See-Me', 'mathvision': 'MathVision'}
RUNS = ['baseline', 'pai', 'vcd', 'vti']
NAMES = {'baseline': 'Baseline', 'pai': 'PAI', 'vcd': 'VCD', 'vti': 'VTI'}
# Baseline is the reference, so it is neutral gray; the methods take categorical slots 1-3 in order.
COLOR = {'baseline': '#8a8a8a', 'pai': '#257de0', 'vcd': '#f47230', 'vti': '#00b894'}
TINT = {'baseline': '#d6d6d6', 'pai': '#b6d5f8', 'vcd': '#fbd0b9', 'vti': '#b3eadf'}
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
FIXED, FIXED_L, BROKEN, BROKEN_L = '#2370cd', '#b6d5f8', '#dc3c3d', '#f6c0c0'

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 13, 'text.color': INK, 'axes.labelcolor': INK2,
    'axes.edgecolor': AXIS, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': GRID,
    'grid.linewidth': 0.8, 'axes.axisbelow': True, 'legend.frameon': False, 'figure.dpi': 200,
    'axes.titlesize': 15, 'axes.titleweight': 'bold', 'axes.titlecolor': INK,
})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name), bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('wrote', os.path.join('docs', 'figures', name))


def bar(ax, x, h, color, bottom=0, width=0.8, edge='white'):
    return ax.bar(x, h, width, bottom=bottom, color=color, edgecolor=edge, linewidth=1.5)


def accuracy():
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, (ds, title) in zip(axes, DATASETS.items()):
        runs = load_runs(os.path.join(ROOT, 'results'), ds)
        acc = [100 * sum(r['correct'] for r in runs[t].values()) / len(runs[t]) for t in RUNS]
        bars = bar(ax, range(4), acc, [COLOR[t] for t in RUNS], width=0.7)
        for b, v in zip(bars, acc):
            ax.text(b.get_x() + b.get_width() / 2, v + 1, f'{v:.1f}', ha='center', fontsize=12, color=INK)
        ax.axhline(acc[0], color=INK2, lw=1, ls=(0, (3, 3)))
        ax.set_xticks(range(4), [NAMES[t] for t in RUNS])
        ax.set_title(title)
    axes[0].set_ylabel('Accuracy (%), 300 questions')
    axes[0].set_ylim(0, 60)
    save(fig, 'fig1_accuracy.png')


def right_answers():
    verdicts = load_judgments(os.path.join(ROOT, 'errors', 'gemini-decision-2-correct'))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    for ax, (ds, title) in zip(axes, DATASETS.items()):
        runs = load_runs(os.path.join(ROOT, 'results'), ds)
        for i, t in enumerate(RUNS):
            right = [r for r in runs[t].values() if r['correct'] and not r['truncated']]
            sound = sum(verdicts[error_key(r)]['primary'] == 'sound' for r in right)
            bar(ax, i, sound, COLOR[t], width=0.7)
            bar(ax, i, len(right) - sound, TINT[t], bottom=sound, width=0.7)
            ax.text(i, sound / 2, str(sound), ha='center', va='center', fontsize=12, color='white',
                    fontweight='bold')
            ax.text(i, len(right) + 2, str(len(right)), ha='center', fontsize=12, color=INK2)
        ax.set_xticks(range(4), [NAMES[t] for t in RUNS])
        ax.set_title(title)
    axes[0].set_ylabel('Right answers (finished)')
    axes[0].set_ylim(0, 135)
    fig.legend(handles=[Patch(color='#555555', label='Sound: correct facts and valid steps'),
                        Patch(color='#cccccc', label='Lucky: right despite a mistake')],
               loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.06), fontsize=12)
    save(fig, 'fig3_sound_vs_lucky.png')


def flips():
    judged = load_judgments(os.path.join(ROOT, 'errors', 'flips-claude-opus-5-5'))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
    for ax, (ds, title) in zip(axes, DATASETS.items()):
        todo = flips_to_judge(os.path.join(ROOT, 'results'), ds)
        for i, m in enumerate(['pai', 'vcd', 'vti']):
            c = Counter((f['direction'], judged[k]['right_is_sound']) for k, f in todo.items()
                        if f['method'] == m and k in judged)
            fs, fl = c[('fixed', True)], c[('fixed', False)]
            bs, bl = c[('broken', True)], c[('broken', False)]
            bar(ax, i, fs, FIXED, width=0.6)
            bar(ax, i, fl, FIXED_L, bottom=fs, width=0.6)
            bar(ax, i, -bs, BROKEN, width=0.6)
            bar(ax, i, -bl, BROKEN_L, bottom=-bs, width=0.6)
            ax.text(i, fs + fl + 1.5, f'+{fs + fl}', ha='center', fontsize=11, color=INK2)
            ax.text(i, -(bs + bl) - 1.5, f'−{bs + bl}', ha='center', va='top', fontsize=11, color=INK2)
            ax.text(i + 0.33, fs / 2 if fs > 3 else fs + 0.5, str(fs), va='center', fontsize=11, color=FIXED,
                    fontweight='bold')
            ax.text(i + 0.33, -bs / 2 if bs > 3 else -bs - 0.5, str(bs), va='center', fontsize=11,
                    color=BROKEN, fontweight='bold')
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(range(3), ['PAI', 'VCD', 'VTI'])
        ax.set_xlim(-0.6, 2.75)
        ax.set_title(title)
    axes[0].set_ylabel('Questions vs. baseline')
    axes[0].set_ylim(-75, 75)
    fig.legend(handles=[Patch(color=FIXED, label='Fixed, sound'), Patch(color=FIXED_L, label='Fixed, lucky'),
                        Patch(color=BROKEN, label='Broken, baseline was sound'),
                        Patch(color=BROKEN_L, label='Broken, baseline was lucky')],
               loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.07), fontsize=11.5)
    save(fig, 'fig2_flips.png')


def errors():
    judged = load_judgments(os.path.join(ROOT, 'errors', 'gemini-decision-2'))
    groups = [('perception', 'Perception', '#257de0'), ('reasoning', 'Reasoning', '#f47230'),
              ('rest', 'Other categories', '#00b894'), ('cut', 'Cut off (no answer)', '#b0b0b0')]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, (ds, title) in zip(axes, DATASETS.items()):
        runs = load_runs(os.path.join(ROOT, 'results'), ds)
        for i, t in enumerate(RUNS):
            c = Counter()
            for r in runs[t].values():
                if r['correct']:
                    continue
                if r['truncated']:
                    c['cut'] += 1
                    continue
                p = judged[error_key(r)]['primary']
                c[p if p in ('perception', 'reasoning') else 'rest'] += 1
            total, bottom = sum(c.values()), 0
            for key, _, color in groups:
                share = 100 * c[key] / total
                bar(ax, i, share, color, bottom=bottom, width=0.7)
                if share >= 7:
                    ax.text(i, bottom + share / 2, f'{share:.0f}%', ha='center', va='center', fontsize=11,
                            color='white', fontweight='bold')
                bottom += share
        ax.set_xticks(range(4), [NAMES[t] for t in RUNS])
        ax.set_title(title)
        ax.grid(False)
    axes[0].set_ylabel('Share of wrong answers (%)')
    axes[0].set_ylim(0, 100)
    fig.legend(handles=[Patch(color=c, label=l) for _, l, c in groups], loc='upper center', ncol=4,
               bbox_to_anchor=(0.5, 1.06), fontsize=12)
    save(fig, 'fig4_error_types.png')


def facts():
    with open(os.path.join(ROOT, 'facts', 'facts_all.json')) as f:
        ids = set(json.load(f))
    before = {t: 0 for t in RUNS}
    after = {t: 0 for t in RUNS}
    for ds in ['visualpuzzles', 'mathvision']:
        b, a = load_runs(os.path.join(ROOT, 'results'), ds), load_runs(os.path.join(ROOT, 'results_facts_all'), ds)
        for t in RUNS:
            before[t] += sum(b[t][q]['correct'] for q in a[t] if q in ids)
            after[t] += sum(a[t][q]['correct'] for q in a[t] if q in ids)
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for i, t in enumerate(RUNS):
        bar(ax, i - 0.19, before[t], TINT[t], width=0.36)
        bar(ax, i + 0.19, after[t], COLOR[t], width=0.36)
        ax.text(i - 0.19, before[t] + 0.8, str(before[t]), ha='center', fontsize=12, color=INK2)
        ax.text(i + 0.19, after[t] + 0.8, str(after[t]), ha='center', fontsize=12, color=INK, fontweight='bold')
    ax.set_xticks(range(4), [NAMES[t] for t in RUNS])
    ax.set_ylabel(f'Right answers (of {len(ids)})')
    ax.set_ylim(0, max(after.values()) * 1.25)
    ax.legend(handles=[Patch(color='#cccccc', label='Without facts'),
                       Patch(color='#555555', label='With verified facts')], loc='upper center',
              bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=12)
    save(fig, 'fig5_facts.png')


def facts_use():
    """Left: how the wrong answers with facts go wrong. Right: how many of the facts' words each response uses,
    next to the question's words as a control for writing style."""
    from facts_table import word_reuse
    with open(os.path.join(ROOT, 'facts', 'facts_all.json')) as f:
        given = json.load(f)
    judged = load_judgments(os.path.join(ROOT, 'errors', 'gemini-decision-2-facts-aware'))
    cats = {t: Counter() for t in RUNS}
    share = {t: [] for t in RUNS}
    qshare = {t: [] for t in RUNS}
    for ds in ['visualpuzzles', 'mathvision']:
        runs = load_runs(os.path.join(ROOT, 'results_facts_all'), ds)
        for t in RUNS:
            for q, r in runs[t].items():
                f, qw = word_reuse(given[q], r['question'], r['response'])
                if f is not None:
                    share[t].append(f)
                qshare[t].append(qw)
                if not r['correct'] and not r['truncated']:
                    c = judged[error_key(r)]['primary']
                    cats[t][c if c in ('evidence_utilization', 'reasoning') else 'other'] += 1
    groups = [('evidence_utilization', 'Ignores or contradicts the facts', '#c0392b'),
              ('reasoning', 'Faulty reasoning', '#7f8c8d'), ('other', 'Other', '#d5d5d5')]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={'width_ratios': [1.35, 1]})
    for i, t in enumerate(RUNS):
        total, bottom = sum(cats[t].values()), 0
        for key, _, color in groups:
            v = 100 * cats[t][key] / total
            left.bar(i, v, bottom=bottom, color=color, width=0.6, edgecolor='white', linewidth=2)
            if v >= 8:
                left.text(i, bottom + v / 2, f'{v:.0f}%', ha='center', va='center', fontsize=12,
                          color='white' if key != 'other' else INK)
            bottom += v
        left.text(i, 102, f'n={total}', ha='center', fontsize=11, color=INK2)
    left.set_xticks(range(4), [NAMES[t] for t in RUNS])
    left.set_ylim(0, 110)
    left.set_ylabel('Share of wrong answers (%)')
    left.set_title('Why answers stay wrong with the facts', loc='left')
    left.legend(handles=[Patch(color=c, label=l) for _, l, c in groups], loc='upper center',
                bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=11)
    means = [100 * sum(share[t]) / len(share[t]) for t in RUNS]
    qmeans = [100 * sum(qshare[t]) / len(qshare[t]) for t in RUNS]
    for i, (t, m, qm) in enumerate(zip(RUNS, means, qmeans)):
        bar(right, i - 0.18, m, COLOR[t], width=0.34)
        bar(right, i + 0.18, qm, '#d5d5d5', width=0.34)
        right.text(i - 0.18, m + 1.5, f'{m:.0f}', ha='center', fontsize=12, fontweight='bold')
        right.text(i + 0.18, qm + 1.5, f'{qm:.0f}', ha='center', fontsize=11, color=INK2)
    right.set_xticks(range(4), [NAMES[t] for t in RUNS])
    right.set_ylim(0, 80)
    right.set_ylabel('Words reused in the answer (%)')
    right.set_title('Uses the facts\' words?', loc='left')
    right.legend(handles=[Patch(color='#555555', label='Fact words (coloured)'),
                          Patch(color='#d5d5d5', label='Question words (control)')],
                 loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=1, fontsize=11)
    save(fig, 'fig6_facts_use.png')


if __name__ == '__main__':
    accuracy()
    flips()
    right_answers()
    errors()
    facts()
    facts_use()
