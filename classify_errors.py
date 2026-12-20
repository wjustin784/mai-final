"""Ask a strong model why each wrong answer is wrong.

  python classify_errors.py --sample 50                                     # dry run, free, no key needed
  python classify_errors.py --sample 50 --submit                            # pilot with Claude (paid)
  python classify_errors.py --sample 50 --submit --model gemini-4-hydrogen  # pilot with Gemini (free tier)
  python classify_errors.py --sample 50 --submit --model gemini-decision-2
  python classify_errors.py --submit [--model ...]                          # everything not judged yet
  python classify_errors.py --correct --submit --model gemini-decision-2    # right answers: sound, or lucky?
  python classify_errors.py --facts facts/facts.json --submit --model gemini-decision-2   # the facts reruns

--sample 50 judges exactly the answers on `label_errors.py sheet --n 50`, so the judges can be compared
with people. --limit 10 instead takes the errors on the first 10 questions of each dataset. Each model writes to its own
folder, errors/<model>/. Safe to interrupt: running the same command again carries on where it stopped.
Claude goes through the Message Batches API (half price); Gemini one request at a time.
--correct judges the right answers instead (Decision models only, written to errors/<model>-correct/): 'sound',
or the category of the mistake the response got right despite.
--facts judges the wrong answers of the reruns with verified facts (results_facts/, Decision models only, written
to errors/<model>-facts-aware/). The judge sees the facts the model was given, and a claim that contradicts one
counts as evidence_utilization, not perception.
"""
import argparse
import json
import os

from mmdiag.data import DATASETS, load_items
from mmdiag.batches import MAX_BYTES, MAX_REQUESTS, collect, cost, read_json, submit_requests, write_json
from mmdiag.judge import (build_params, correct_to_judge, encode_image, errors_to_judge, load_judgments,
                          prompt_version)

ROOT = os.path.dirname(os.path.abspath(__file__))


def submit(client, out, todo, model, effort):
    """Send `todo` in as few batches as the size limits allow."""
    submit_requests(client, out, ((key, info, build_params(row, image, model, effort))
                                  for key, info, row, image in with_images(todo)), MAX_REQUESTS, MAX_BYTES)


def with_images(todo):
    """(key, info, row, image) for every answer to judge, loading each dataset's pictures once."""
    for dataset, rows in todo.items():
        if not rows:
            continue
        needed = {r['id'] for r in rows.values()}
        images = {i.id: encode_image(i.image) for i in load_items(dataset) if i.id in needed}
        for key, row in rows.items():
            yield key, {'dataset': dataset, 'id': row['id']}, row, images[row['id']]


def run_gemini(args, todo):
    from mmdiag.gemini import DailyLimit, judge_all
    path = os.path.join(args.out, 'judgments.jsonl')

    def save(judgment):
        with open(path, 'a') as f:
            f.write(json.dumps(judgment, ensure_ascii=False) + '\n')

    try:
        failures = judge_all(args.model, args.effort, with_images(todo), save, args.rpm, correct=args.correct,
                             facts=args.facts)
    except DailyLimit as e:
        print(f'Daily free quota used up; run the same command tomorrow to continue.\n{e}')
        return
    for key, why in failures.items():
        print(f'NOT JUDGED {key}: {why}')
    if failures:
        print(f'{len(failures)} failed. Run the same command again to retry them.')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', nargs='+', choices=list(DATASETS), default=list(DATASETS))
    ap.add_argument('--limit', type=int, help='only the first N questions of each dataset')
    ap.add_argument('--sample', type=int, help='only the N answers of the labelling sheet of that size')
    ap.add_argument('--correct', action='store_true', help='judge right answers: sound, or right by luck?')
    ap.add_argument('--facts', help='JSON {id: [fact, ...]} the reruns used: judge results_facts/ seeing the facts')
    ap.add_argument('--submit', action='store_true', help='really send the requests (costs money)')
    ap.add_argument('--model', default='claude-opus-5-5',
                    help='claude-*, gemini-decision-*, or another gemini-* model')
    ap.add_argument('--effort', default='high', choices=['low', 'medium', 'high', 'xhigh', 'max'],
                    help='how hard the judge thinks (Gemini: thinking level; ignored by Decision models)')
    ap.add_argument('--rpm', type=float, default=10, help='Gemini only: at most this many requests a minute')
    ap.add_argument('--results', help='default: results/, or results_facts/ with --facts')
    ap.add_argument('--out', help='default: errors/<model>')
    ap.add_argument('--poll', type=float, default=30, help='seconds between status checks')
    args = ap.parse_args()
    args.results = args.results or os.path.join(ROOT, 'results_facts' if args.facts else 'results')
    args.out = args.out or os.path.join(ROOT, 'errors', args.model + ('-correct' if args.correct else
                                                                      '-facts-aware' if args.facts else ''))
    if args.facts:
        if not args.model.startswith('gemini-decision') or args.correct or args.sample:
            ap.error('--facts needs a gemini-decision-* model, and goes with neither --correct nor --sample')
        with open(args.facts) as f:
            args.facts = json.load(f)
    if args.correct and not args.model.startswith('gemini-decision'):
        ap.error('--correct needs a gemini-decision-* model')
    if args.correct and args.sample:
        ap.error('--sample picks wrong answers; use --limit with --correct')
    gemini = args.model.startswith('gemini')
    if gemini and args.effort == 'max':
        ap.error('Gemini has no "max" thinking level; use xhigh or lower')
    if gemini and 'decision' in args.model:
        args.effort = None

    config = {'model': args.model, 'effort': args.effort, 'prompt_version': prompt_version(args.correct, bool(args.facts))}
    config_path = os.path.join(args.out, 'config.json')
    if read_json(config_path, config) != config:
        ap.error(f'{args.out} holds judgments made with other settings ({config_path}). '
                 'Use another --out so the two are not mixed.')

    client = None
    if args.submit and gemini:
        os.makedirs(args.out, exist_ok=True)
        write_json(config_path, config)
    elif args.submit:
        import anthropic
        client = anthropic.Anthropic()
        os.makedirs(args.out, exist_ok=True)
        write_json(config_path, config)
        collect(client, args.out, args.poll)
    elif waiting := read_json(os.path.join(args.out, 'pending_batches.json'), {}):
        print(f'{len(waiting)} batch(es) already submitted; add --submit to collect them.')

    done = load_judgments(args.out)
    keep = None
    if args.sample:
        from label_errors import pick
        keep = {key for key, _ in pick(args.results, args.sample)}
    select = correct_to_judge if args.correct else errors_to_judge
    todo = {d: {k: r for k, r in select(args.results, d, args.limit).items()
                if k not in done and (keep is None or k in keep)
                and (not args.facts or r['id'] in args.facts)} for d in args.dataset}
    for d, rows in todo.items():
        print(f'{d:14s} {len(rows):5d} answers to judge')
    n = sum(map(len, todo.values()))
    each = cost(done, args.model)
    print(f"{'total':14s} {n:5d}   " + (f'about ${n * each:.2f}, from {len(done)} judgments so far' if each else
                                        'free tier' if gemini else
                                        'cost unknown until a pilot (--sample 50 --submit) has run'))
    if not args.submit:
        print('Dry run, nothing sent.')
    elif n:
        if gemini:
            run_gemini(args, todo)
        else:
            submit(client, args.out, todo, args.model, args.effort)
            collect(client, args.out, args.poll)
        done = load_judgments(args.out)
        print(f'{len(done)} judgments in {args.out}')
        if each := cost(done, args.model):
            print(f'cost so far: about ${each * len(done):.2f} (${each:.4f} each)')


if __name__ == '__main__':
    main()
