"""What does each method fix or break? Compare the baseline's and the method's responses on every question where
exactly one of them is right, and ask Claude what the wrong one misread.

  python flip_judge.py                      # dry run: how many pairs, estimated cost
  python flip_judge.py --pilot 20 --submit  # 20 pairs spread over datasets, methods and directions
  python flip_judge.py --submit             # every pair not judged yet (resumes after an interrupt)
  python flip_judge.py --table              # what was misread, fixed vs broken, per method

The judge sees the two responses in a hash-fixed order, labelled only "reached / did not reach the reference";
it is never told which run or method wrote which, or whether the pair is a fix or a break.
"""
import argparse
import os
import random
from collections import Counter, defaultdict

from mmdiag.batches import collect, cost, read_json, submit_requests, write_json
from mmdiag.data import DATASETS, load_items
from mmdiag.judge import (VISUAL_KINDS, build_flip_params, encode_image, flip_prompt_version, flips_to_judge,
                          load_judgments)
from summarize import mcnemar

ROOT = os.path.dirname(os.path.abspath(__file__))


def pilot(todo, n, seed=0):
    """n pairs, spread evenly over dataset x method x direction."""
    cells = defaultdict(list)
    for key, f in sorted(todo.items()):
        cells[(f['dataset'], f['method'], f['direction'])].append(key)
    rng = random.Random(seed)
    for keys in cells.values():
        rng.shuffle(keys)
    picked, i = [], 0
    while len(picked) < n and any(i < len(k) for k in cells.values()):
        picked += [k[i] for k in cells.values() if i < len(k)]
        i += 1
    return set(picked[:n])


def requests(todo, model, effort):
    for dataset in {f['dataset'] for f in todo.values()}:
        mine = {k: f for k, f in todo.items() if f['dataset'] == dataset}
        ids = {f['id'] for f in mine.values()}
        images = {i.id: encode_image(i.image) for i in load_items(dataset) if i.id in ids}
        for key, f in mine.items():
            info = {k: f[k] for k in ('dataset', 'id', 'method', 'direction')}
            yield key, info, build_flip_params(key, f, images[f['id']], model, effort)


def table(judgments):
    """Per dataset: for each visual kind (and the non-perception categories), fixed / broken per method."""
    rows = defaultdict(lambda: defaultdict(Counter))
    for j in judgments.values():
        kind = j['visual_kind'] if j['primary'] == 'perception' else f"({j['primary']})"
        rows[j['dataset']][kind][(j['method'], j['direction'])] += 1
    for dataset in sorted(rows):
        methods = sorted({m for c in rows[dataset].values() for m, _ in c})
        print(f'\n## {dataset}\n')
        print('| what the wrong response got wrong | ' + ' | '.join(f'{m} fixed / broken' for m in methods) + ' |')
        print('|---|' + '---|' * len(methods))
        order = [k for k in VISUAL_KINDS if k != 'not_visual'] + sorted(k for k in rows[dataset] if k[0] == '(')
        for kind in order:
            c = rows[dataset].get(kind)
            if not c:
                continue
            cells = []
            for m in methods:
                fx, br = c[(m, 'fixed')], c[(m, 'broken')]
                star = '**' if fx + br and mcnemar(fx, br) < 0.05 else ''
                cells.append(f'{star}+{fx} / −{br}{star}')
            print(f'| {kind} | ' + ' | '.join(cells) + ' |')
    sound = Counter((j['dataset'], j['method'], j['direction']) for j in judgments.values() if j['right_is_sound'])
    print(f"\nPairs whose right answer is sound (correct facts, valid steps), not luck: "
          f"{sum(sound.values())} of {len(judgments)}")
    for dataset in sorted({d for d, _, _ in sound}):
        print(f'  {dataset}: ' + ', '.join(f"{m} +{sound[(dataset, m, 'fixed')]} / −{sound[(dataset, m, 'broken')]}"
                                          for m in sorted({m for d, m, _ in sound if d == dataset})))
    print('fixed = the method is right where the baseline was wrong; the row is what the baseline misread. '
          'broken = the reverse; the row is what the method misread. Bold: p < 0.05, uncorrected.')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', nargs='+', choices=list(DATASETS), default=list(DATASETS))
    ap.add_argument('--pilot', type=int, help='only this many pairs, spread over datasets, methods, directions')
    ap.add_argument('--submit', action='store_true', help='really send the requests (costs money)')
    ap.add_argument('--table', action='store_true', help='print the result tables and stop')
    ap.add_argument('--model', default='claude-opus-5-5')
    ap.add_argument('--effort', default='high', choices=['low', 'medium', 'high', 'xhigh', 'max'])
    ap.add_argument('--results', default=os.path.join(ROOT, 'results'))
    ap.add_argument('--out', help='default: errors/flips-<model>')
    ap.add_argument('--poll', type=float, default=30)
    args = ap.parse_args()
    args.out = args.out or os.path.join(ROOT, 'errors', f'flips-{args.model}')

    if args.table:
        table(load_judgments(args.out))
        return
    config = {'model': args.model, 'effort': args.effort, 'prompt_version': flip_prompt_version()}
    config_path = os.path.join(args.out, 'config.json')
    if read_json(config_path, config) != config:
        ap.error(f'{args.out} holds judgments made with other settings; use another --out.')
    client = None
    if args.submit:
        import anthropic
        client = anthropic.Anthropic()
        os.makedirs(args.out, exist_ok=True)
        write_json(config_path, config)
        collect(client, args.out, args.poll)

    done = load_judgments(args.out)
    todo = {}
    for d in args.dataset:
        todo.update({k: f for k, f in flips_to_judge(args.results, d).items() if k not in done})
    if args.pilot:
        keep = pilot(todo, args.pilot)
        todo = {k: f for k, f in todo.items() if k in keep}
    print(Counter((f['dataset'], f['direction']) for f in todo.values()))
    each = cost(done, args.model)
    print(f'{len(todo)} pairs to judge' + (f', about ${len(todo) * each:.2f}' if each else
                                          ', about $0.015 each (two responses per request)'))
    if not args.submit:
        print('Dry run, nothing sent.')
        return
    if todo:
        submit_requests(client, args.out, requests(todo, args.model, args.effort))
        collect(client, args.out, args.poll)
    done = load_judgments(args.out)
    print(f'{len(done)} judgments in {args.out}')
    if each := cost(done, args.model):
        print(f'cost so far: about ${each * len(done):.2f} (${each:.4f} each)')


if __name__ == '__main__':
    main()
