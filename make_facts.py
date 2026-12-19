"""Draft the visual facts for the "give the model the facts" experiment. Claude writes them; two people check them
with review_facts.py before anything is run.

  python make_facts.py                 # dry run: which questions
  python make_facts.py --submit        # ask Claude (about $1), writes facts/draft.json

Questions: the baseline got them wrong, did not run out of tokens, and the error judge called the mistake
perception. Spread over the datasets' question categories, fixed seed. Do-You-See-Me is left out: there the
visual facts are the answer.
"""
import argparse
import hashlib
import json
import os
from collections import defaultdict

from mmdiag.batches import collect, read_json, submit_requests, write_json
from mmdiag.config import stable_seed
from mmdiag.data import load_items
from mmdiag.judge import _STR, case_text, encode_image, error_key, load_judgments, load_runs

ROOT = os.path.dirname(os.path.abspath(__file__))

SYSTEM = """You write the visual facts a careful reader would need to answer a visual question, for an \
experiment that separates seeing from reasoning. A model will get your facts before the question, so they must \
be correct and must not do the reasoning for it.

Rules:
- State only what can be seen in the image: objects, counts, positions, directions, shapes, colours, labels, \
numbers and lengths written in the figure, which element is where in each panel or option.
- Cover every visual fact the solution depends on, including the facts about each answer option that matter.
- Never state the answer, which option is right or wrong, the rule of a pattern, a computation, or a conclusion. \
"The arrow in panel 3 points left" is fine; "the arrows rotate 90 degrees each step" is not.
- Short, plain sentences, one fact each, usually 4 to 12 facts.
- If you cannot read something with confidence, leave it out and list it under uncertain.

You also see the reference answer and a response that got it wrong. Use them only to know which visual details \
matter; do not copy the response's claims without checking them against the image."""

SCHEMA = {
    'type': 'object',
    'properties': {
        'facts': {'type': 'array', 'items': _STR},
        'sufficient': {'type': 'boolean'},
        'uncertain': {'type': 'array', 'items': _STR},
    },
    'additionalProperties': False,
}
SCHEMA['required'] = list(SCHEMA['properties'])
VERSION = hashlib.sha256((SYSTEM + json.dumps(SCHEMA)).encode()).hexdigest()[:12]


def choose(results, judge, per_dataset, datasets, seed=42):
    """{key: baseline row}: per_dataset questions per dataset, round-robin over categories."""
    labels = load_judgments(judge)
    chosen = {}
    for dataset in datasets:
        by_cat = defaultdict(list)
        for row in load_runs(results, dataset)['baseline'].values():
            key = error_key(row)
            if not row['correct'] and not row['truncated'] and labels.get(key, {}).get('primary') == 'perception':
                by_cat[row['meta']['category']].append((stable_seed(seed, key), key, row))
        queues = [sorted(v) for _, v in sorted(by_cat.items())]
        picked, i = [], 0
        while len(picked) < per_dataset and any(i < len(q) for q in queues):
            picked += [q[i] for q in queues if i < len(q)]
            i += 1
        chosen.update({key: row for _, key, row in picked[:per_dataset]})
    return chosen


def requests(chosen, model, effort):
    for dataset in sorted({r['dataset'] for r in chosen.values()}):
        rows = {k: r for k, r in chosen.items() if r['dataset'] == dataset}
        images = {i.id: encode_image(i.image) for i in load_items(dataset) if i.id in {r['id'] for r in rows.values()}}
        for key, row in rows.items():
            yield key, {'dataset': dataset, 'id': row['id']}, {
                'model': model, 'max_tokens': 16000, 'system': SYSTEM,
                'output_config': {'effort': effort, 'format': {'type': 'json_schema', 'schema': SCHEMA}},
                'messages': [{'role': 'user', 'content': [
                    {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png',
                                                 'data': images[row['id']]}},
                    {'type': 'text', 'text': case_text(row)}]}]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', nargs='+', default=['visualpuzzles', 'mathvision'])
    ap.add_argument('--n', type=int, default=30, help='questions per dataset')
    ap.add_argument('--submit', action='store_true')
    ap.add_argument('--model', default='claude-opus-5-5')
    ap.add_argument('--effort', default='high')
    ap.add_argument('--results', default=os.path.join(ROOT, 'results'))
    ap.add_argument('--judge', default=os.path.join(ROOT, 'errors', 'gemini-decision-2'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'facts'))
    args = ap.parse_args()

    chosen = choose(args.results, args.judge, args.n, args.dataset)
    print(f'{len(chosen)} questions: ' + ', '.join(f'{d} {sum(r["dataset"] == d for r in chosen.values())}'
                                                  for d in args.dataset))
    config = {'model': args.model, 'effort': args.effort, 'version': VERSION}
    if read_json(os.path.join(args.out, 'config.json'), config) != config:
        ap.error(f'{args.out} holds facts made with other settings; use another --out.')
    if not args.submit:
        print('Dry run, nothing sent.')
        return
    import anthropic
    client = anthropic.Anthropic()
    os.makedirs(args.out, exist_ok=True)
    write_json(os.path.join(args.out, 'config.json'), config)
    collect(client, args.out, 30)
    done = load_judgments(args.out)
    todo = {k: r for k, r in chosen.items() if k not in done}
    if todo:
        submit_requests(client, args.out, requests(todo, args.model, args.effort))
        collect(client, args.out, 30)
    done = load_judgments(args.out)
    draft = {j['id']: {'dataset': j['dataset'], 'facts': j['facts'], 'sufficient': j['sufficient'],
                       'uncertain': j['uncertain']} for k, j in done.items() if k in chosen}
    write_json(os.path.join(args.out, 'draft.json'), draft)
    print(f'{len(draft)} drafts in {args.out}/draft.json; '
          f'{sum(not d["sufficient"] for d in draft.values())} marked not sufficient')


if __name__ == '__main__':
    main()
