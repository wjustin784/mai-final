"""Read the saved answers side by side. No GPU needed.

  python show.py mathvision                        # overview: which questions each method fixed/broke
  python show.py mathvision --method pai --broke   # list questions PAI broke (or --fixed)
  python show.py mathvision mathvision_59          # one question: all methods' full answers
  python show.py mathvision mathvision_59 --image question.png   # also save its picture
"""
import argparse
import glob
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))


def load(results, dataset):
    runs = {}
    for path in sorted(glob.glob(os.path.join(results, dataset, '*.jsonl'))):
        with open(path) as f:
            runs[os.path.basename(path)[:-6]] = {r['id']: r for r in map(json.loads, f)}
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset')
    ap.add_argument('id', nargs='?')
    ap.add_argument('--method')
    side = ap.add_mutually_exclusive_group()
    side.add_argument('--fixed', action='store_true', help='baseline wrong, method right')
    side.add_argument('--broke', action='store_true', help='baseline right, method wrong')
    ap.add_argument('--image', metavar='FILE', help='save the picture of the question')
    ap.add_argument('--results', default=os.path.join(ROOT, 'results'))
    args = ap.parse_args()

    runs = load(args.results, args.dataset)
    if 'baseline' not in runs:
        ap.error(f'no baseline results for {args.dataset!r} in {args.results}')
    base = runs['baseline']

    if args.id:
        if args.id not in base:
            ap.error(f'{args.id!r} is not among the evaluated questions')
        r = base[args.id]
        print(f"{args.id}   {r['meta']['category']}\n\n{r['question']}")
        for letter, option in zip('ABCDEFGHIJ', r['options']):
            print(f'  ({letter}) {option}')
        print(f"\nCorrect answer: {r['answer']}")
        for name, run in runs.items():
            if args.id in run:
                r = run[args.id]
                verdict = 'PENDING' if r['correct'] is None else 'RIGHT' if r['correct'] else 'WRONG'
                print(f"\n{'=' * 78}\n{name}: {verdict}, answered {r['extracted']}"
                      f"{' (hit token limit)' if r['truncated'] else ''}\n{'=' * 78}\n{r['response']}")
        if args.image:
            from mmdiag.data import load_items
            next(i for i in load_items(args.dataset) if i.id == args.id).image.save(args.image)
            print(f'\nPicture saved to {args.image}')
        return

    if args.method and args.method not in runs:
        ap.error(f'unknown method {args.method!r}; available: {", ".join(runs)}')
    for name in [args.method] if args.method else [m for m in runs if m != 'baseline']:
        run = runs[name]
        pairs = [(i, base[i]['correct'], run[i]['correct']) for i in base if i in run and base[i]['correct'] is not None and run[i]['correct'] is not None]
        for label, ids, hidden in (('fixed', [i for i, b, m in pairs if m and not b], args.broke),
                                   ('broke', [i for i, b, m in pairs if b and not m], args.fixed)):
            if hidden:
                continue
            print(f'\n{name} {label} {len(ids)}:')
            if args.method:
                for i in ids:
                    print(f"  {i:20s} gold {base[i]['answer']!s:8} baseline {base[i]['extracted']!s:8} "
                          f"{name} {run[i]['extracted']!s:8} {base[i]['question'][:60]!r}")
            else:
                print('  ' + ' '.join(ids[:8]) + (' ...' if len(ids) > 8 else ''))


if __name__ == '__main__':
    main()
