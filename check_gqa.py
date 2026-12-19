"""Check local GQA files and deterministic selection; no GPU, network, or model loading.

  python check_gqa.py --limit 100 --manifest cache/gqa/selection100.json
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from mmdiag.data import load_items


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--limit', type=int, default=100)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--manifest', type=Path)
    args = ap.parse_args()
    if args.limit < 1:
        ap.error('--limit must be positive')
    items = load_items('gqa', args.limit, args.seed)
    if len(items) != args.limit:
        raise SystemExit(f'Requested {args.limit} questions; only {len(items)} available')
    print(f'{len(items)} questions, {len({i.meta["image_id"] for i in items})} distinct images')
    print('Categories:', dict(Counter(i.meta['category'] for i in items)))
    for it in items[:5]:
        print(f'{it.id} | image {it.meta["image_id"]} {it.image.size} | {it.question} | gold={it.answer}')
    if args.manifest:
        manifest = {'dataset': 'gqa', 'split': 'val_balanced', 'version': '1.2',
                    'seed': args.seed, 'limit': args.limit,
                    'items': [{'id': it.id, 'question': it.question, 'answer': it.answer,
                               'answer_type': it.answer_type, 'meta': it.meta} for it in items]}
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
        print(f'Selection manifest saved to {args.manifest}')


if __name__ == '__main__':
    main()
