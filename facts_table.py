"""Accuracy with and without verified visual facts, on the questions in facts/facts.json.

  python facts_table.py [--facts facts/facts_all.json] [--with-facts results_facts_all]
  python facts_table.py --facts facts/facts.json --with-facts results_facts     # round 1 only (39 questions)

Every question was picked because the baseline got it wrong without facts (and Decision called it perception),
so the baseline's accuracy without facts is 0 by construction. If --errors holds Decision judgments of the
wrong answers with facts (classify_errors.py --facts facts/facts.json ...), their categories are listed, and each
method is compared with the baseline on the questions both got wrong: how often only one of the two is judged
evidence_utilization (the response does not use the facts it was given). errors/gemini-decision-2-facts holds an
older judging in which the judge did not see the facts. A last table needs no judge: the share of the facts' word
4-grams that each response repeats, compared with the baseline question by question (sign test).
"""
import argparse
import json
import os
import re
from collections import Counter

from mmdiag.judge import error_key, load_judgments, load_runs
from summarize import mcnemar

ROOT = os.path.dirname(os.path.abspath(__file__))


def fact_overlap(facts, response, n=4):
    """Share of the facts' word n-grams that the response repeats word for word: a judge-free sign of whether
    the response works from the facts it was given."""
    def grams(text):
        w = re.findall(r'[a-z0-9]+', text.lower())
        return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
    given = grams(' '.join(facts))
    return len(given & grams(response)) / max(1, len(given))


# Same word lists as scripts/method_analysis/facts2.py, so the poster figure matches docs/NEW_FINDINGS.md.
STOP = set("""the a an of in to is are there how many what which and or with that this it its be as at by for from on
each one two three four five six seven eight nine ten other has have shows show figure image left right top bottom side
front back same than into its they them their these those both all any some not no only also very can there's
labelled labeled""".split())


def content_words(text):
    words = re.findall(r"[a-z]+|\d+(?:\.\d+)?", text.lower())
    return {w for w in words if (w not in STOP and len(w) > 2) or w.isdigit()}


def word_reuse(facts, question, response):
    """Share of the facts' content words (those not already in the question) that the response uses, and, as a
    control for writing style, the share of the question's content words it uses. None when there are no such words."""
    used = set(re.findall(r"[a-z]+|\d+(?:\.\d+)?", response.lower()))
    q = content_words(question)
    f = content_words(' '.join(facts)) - q
    return (len(f & used) / len(f) if f else None), len(q & used) / max(1, len(q))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--facts', default=os.path.join(ROOT, 'facts', 'facts_all.json'))
    ap.add_argument('--results', default=os.path.join(ROOT, 'results'))
    ap.add_argument('--with-facts', default=os.path.join(ROOT, 'results_facts_all'))
    ap.add_argument('--errors', default=os.path.join(ROOT, 'errors', 'gemini-decision-2-facts-aware'))
    args = ap.parse_args()
    with open(args.facts) as f:
        given = json.load(f)
    ids = set(given)
    overlap = {}   # tag -> {id: share of the facts repeated}
    judged = load_judgments(args.errors)

    labels = {}   # (tag, id) -> category of the wrong answer with facts, both datasets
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
            overlap.setdefault(tag, {}).update({q: fact_overlap(given[q], a[q]['response']) for q in qs})
            for q in qs:
                if not a[q]['correct'] and not a[q]['truncated'] and (k := error_key(a[q])) in judged:
                    labels[tag, q] = judged[k]['primary']
            cats = Counter(labels[tag, q] for q in qs if (tag, q) in labels)
            print(f'| {tag} | {n0}/{len(qs)} | {n1}/{len(qs)} | +{gained} / -{lost} '
                  f'(p={mcnemar(gained, lost):.2g}) | {cut} | '
                  + (', '.join(f'{c} {n}' for c, n in cats.most_common()) or '-') + ' |')

    tags = sorted({t for t, _ in labels}, key=lambda t: t != 'baseline')
    if labels and tags[0] == 'baseline':
        print('\n## evidence_utilization, paired with the baseline (questions both got wrong, both datasets)\n')
        print('| run | both wrong | only the method does not use the facts | only the baseline | p |\n|---|---|---|---|---|')
        eu = 'evidence_utilization'
        for tag in tags[1:]:
            both = [q for t, q in labels if t == tag and ('baseline', q) in labels]
            only_m = sum(labels[tag, q] == eu != labels['baseline', q] for q in both)
            only_b = sum(labels['baseline', q] == eu != labels[tag, q] for q in both)
            print(f'| {tag} | {len(both)} | {only_m} | {only_b} | {mcnemar(only_m, only_b):.2g} |')

    if overlap.get('baseline'):
        base = overlap['baseline']
        print('\n## Share of the given facts repeated in the response (word 4-grams; no judge, all questions)\n')
        print('| run | mean | repeats more than the baseline | less | p (sign test) |\n|---|---|---|---|---|')
        for tag, share in overlap.items():
            more = sum(share[q] > base[q] for q in share)
            less = sum(share[q] < base[q] for q in share)
            print(f'| {tag} | {sum(share.values()) / len(share):.0%} | '
                  + ('- | - | - |' if tag == 'baseline' else f'{more} | {less} | {mcnemar(more, less):.2g} |'))


if __name__ == '__main__':
    main()
