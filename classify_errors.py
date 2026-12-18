"""Ask a strong model why each wrong answer is wrong.

  python classify_errors.py --sample 50                                     # dry run, free, no key needed
  python classify_errors.py --sample 50 --submit                            # pilot with Claude (paid)
  python classify_errors.py --sample 50 --submit --model gemini-4-hydrogen  # pilot with Gemini (free tier)
  python classify_errors.py --sample 50 --submit --model gemini-decision-2
  python classify_errors.py --submit [--model ...]                          # everything not judged yet

--sample 50 judges exactly the answers on `label_errors.py sheet --n 50`, so the judges can be compared
with people. --limit 10 instead takes the errors on the first 10 questions of each dataset. Each model writes to its own
folder, errors/<model>/. Safe to interrupt: running the same command again carries on where it stopped.
Claude goes through the Message Batches API (half price); Gemini one request at a time.
"""
import argparse
import json
import os
import time

from mmdiag.data import DATASETS, load_items
from mmdiag.judge import build_params, encode_image, errors_to_judge, load_judgments, prompt_version

ROOT = os.path.dirname(os.path.abspath(__file__))
PRICES = {'claude-opus-5-5': (4, 20), 'claude-sonnet-5-5': (2, 10)}   # $ per 1M tokens in/out, before batch -50%
MAX_REQUESTS, MAX_BYTES = 10_000, 200_000_000                        # API limits: 100,000 and 256 MB


def read_json(path, default):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


def write_json(path, value):
    with open(path + '.tmp', 'w') as f:
        json.dump(value, f, indent=1)
    os.replace(path + '.tmp', path)


def parse_result(result, info):
    """(judgment, None) or (None, why it failed)."""
    if result.result.type != 'succeeded':
        error = getattr(result.result, 'error', None)
        return None, f'{result.result.type} {getattr(getattr(error, "error", None), "message", "")}'.strip()
    msg = result.result.message
    if msg.stop_reason != 'end_turn':
        return None, f'stop_reason={msg.stop_reason}'
    try:
        verdict = json.loads(next(b.text for b in msg.content if b.type == 'text'))
    except (StopIteration, ValueError):
        return None, 'no valid JSON'
    return {'key': result.custom_id, **info, **verdict,
            'usage': {'input': msg.usage.input_tokens, 'output': msg.usage.output_tokens}}, None


def collect(client, out, poll):
    """Wait for every saved batch and append its judgments."""
    state = os.path.join(out, 'pending_batches.json')
    pending = read_json(state, {})
    failures = {}
    for batch_id, infos in list(pending.items()):
        while (batch := client.messages.batches.retrieve(batch_id)).processing_status != 'ended':
            print(f'{batch_id}: {batch.request_counts.processing} of {len(infos)} still running', flush=True)
            time.sleep(poll)
        done = load_judgments(out)
        with open(os.path.join(out, 'judgments.jsonl'), 'a') as f:
            for result in client.messages.batches.results(batch_id):
                judgment, why = parse_result(result, infos[result.custom_id])
                if judgment is None:
                    failures[result.custom_id] = why
                elif result.custom_id not in done:
                    f.write(json.dumps(judgment, ensure_ascii=False) + '\n')
        del pending[batch_id]
        write_json(state, pending)
    for key, why in failures.items():
        print(f'NOT JUDGED {key}: {why}')
    if failures:
        print(f'{len(failures)} failed. Run the same command again to retry them.')


def submit(client, out, todo, model, effort):
    """Send `todo` in as few batches as the size limits allow."""
    state = os.path.join(out, 'pending_batches.json')
    chunk, infos, size = [], {}, 0

    def flush():
        nonlocal chunk, infos, size
        if chunk:
            batch = client.messages.batches.create(requests=chunk)
            write_json(state, {**read_json(state, {}), batch.id: infos})
            print(f'submitted {batch.id}: {len(chunk)} answers', flush=True)
        chunk, infos, size = [], {}, 0

    for key, info, row, image in with_images(todo):
        params = build_params(row, image, model, effort)
        n = len(json.dumps(params))
        if chunk and (len(chunk) >= MAX_REQUESTS or size + n > MAX_BYTES):
            flush()
        chunk.append({'custom_id': key, 'params': params})
        infos[key] = info
        size += n
    flush()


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
        failures = judge_all(args.model, args.effort, with_images(todo), save, args.rpm)
    except DailyLimit as e:
        print(f'Daily free quota used up; run the same command tomorrow to continue.\n{e}')
        return
    for key, why in failures.items():
        print(f'NOT JUDGED {key}: {why}')
    if failures:
        print(f'{len(failures)} failed. Run the same command again to retry them.')


def cost(judgments, model):
    """Average $ per judgment, measured from the saved usage."""
    if not judgments or model not in PRICES:
        return None
    p_in, p_out = PRICES[model]
    total = sum(j['usage']['input'] * p_in + j['usage']['output'] * p_out for j in judgments.values())
    return total / 1e6 / 2 / len(judgments)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', nargs='+', choices=list(DATASETS), default=list(DATASETS))
    ap.add_argument('--limit', type=int, help='only the first N questions of each dataset')
    ap.add_argument('--sample', type=int, help='only the N answers of the labelling sheet of that size')
    ap.add_argument('--submit', action='store_true', help='really send the requests (costs money)')
    ap.add_argument('--model', default='claude-opus-5-5',
                    help='claude-*, gemini-decision-*, or another gemini-* model')
    ap.add_argument('--effort', default='high', choices=['low', 'medium', 'high', 'xhigh', 'max'],
                    help='how hard the judge thinks (Gemini: thinking level; ignored by Decision models)')
    ap.add_argument('--rpm', type=float, default=10, help='Gemini only: at most this many requests a minute')
    ap.add_argument('--results', default=os.path.join(ROOT, 'results'))
    ap.add_argument('--out', help='default: errors/<model>')
    ap.add_argument('--poll', type=float, default=30, help='seconds between status checks')
    args = ap.parse_args()
    args.out = args.out or os.path.join(ROOT, 'errors', args.model)
    gemini = args.model.startswith('gemini')
    if gemini and args.effort == 'max':
        ap.error('Gemini has no "max" thinking level; use xhigh or lower')
    if gemini and 'decision' in args.model:
        args.effort = None

    config = {'model': args.model, 'effort': args.effort, 'prompt_version': prompt_version()}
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
    todo = {d: {k: r for k, r in errors_to_judge(args.results, d, args.limit).items()
                if k not in done and (keep is None or k in keep)} for d in args.dataset}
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
