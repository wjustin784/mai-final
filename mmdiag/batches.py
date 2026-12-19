"""Claude Message Batches: submit, wait, collect, resume. Shared by every script that asks Claude in bulk.

State lives in the output folder: pending_batches.json (submitted, not yet collected) and judgments.jsonl.
"""
import json
import os
import time

from mmdiag.judge import load_judgments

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


def submit_requests(client, out, requests, max_requests=MAX_REQUESTS, max_bytes=MAX_BYTES):
    """Send (custom_id, info, params) triples in as few batches as the size limits allow. The batch ids and
    infos are saved in `out` first, so `collect` can finish them even from a new process."""
    state = os.path.join(out, 'pending_batches.json')
    chunk, infos, size = [], {}, 0

    def flush():
        nonlocal chunk, infos, size
        if chunk:
            batch = client.messages.batches.create(requests=chunk)
            write_json(state, {**read_json(state, {}), batch.id: infos})
            print(f'submitted {batch.id}: {len(chunk)} requests', flush=True)
        chunk, infos, size = [], {}, 0

    for key, info, params in requests:
        n = len(json.dumps(params))
        if chunk and (len(chunk) >= max_requests or size + n > max_bytes):
            flush()
        chunk.append({'custom_id': key, 'params': params})
        infos[key] = info
        size += n
    flush()


def cost(judgments, model):
    """Average $ per judgment, measured from the saved usage."""
    if not judgments or model not in PRICES:
        return None
    p_in, p_out = PRICES[model]
    total = sum(j['usage']['input'] * p_in + j['usage']['output'] * p_out for j in judgments.values())
    return total / 1e6 / 2 / len(judgments)
