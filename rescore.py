"""Re-apply mmdiag/scoring.py to saved responses (no GPU), e.g. after improving the parser.

  python rescore.py [--results results]
"""
import argparse
import glob
import json
import os

from mmdiag.data import load_items
from mmdiag.scoring import score

ap = argparse.ArgumentParser()
ap.add_argument('--results', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results'))
args = ap.parse_args()
items = {}
for path in sorted(glob.glob(os.path.join(args.results, '*', '*.jsonl'))):
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    if not rows:
        continue
    name = rows[0]['dataset']
    if name not in items:
        items[name] = {it.id: it for it in load_items(name)}
    changed = 0
    for r in rows:
        new = score(r['response'], items[name][r['id']])
        changed += new['correct'] != r['correct']
        r.update(new)
    with open(path + '.tmp', 'w') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    os.replace(path + '.tmp', path)
    print(f'{path}: {changed} verdicts changed')
