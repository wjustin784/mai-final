"""Run one method on one dataset and write one JSON line per question.

  python run.py --dataset visualpuzzles --method pai --limit 300
  python run.py --dataset mathvision --method vcd --set vcd.alpha=0.5 --tag vcd_a0.5
  python run.py --dataset visualpuzzles mathvision --method baseline pai vcd vti --facts facts.json
--facts runs only the questions in that file ({id: [fact, ...]}, from review_facts.py merge), with the facts
put before the question, and writes to results_facts/ unless --out is given.
Re-running the same command resumes; raising --limit extends the run.
"""
import argparse
import json
import os
import time

import torch
from tqdm import tqdm

from mmdiag.config import ROOT, load_config, seed_all
from mmdiag.data import DATASETS, load_items
from mmdiag.decode import generate
from mmdiag.interventions import METHODS, build
from mmdiag.model import VLM, build_question
from mmdiag.scoring import score


def run_one(vlm, cfg, dataset, method, limit, out_dir, tag=None, facts=None):
    tag = tag or method
    folder = os.path.join(out_dir, dataset)
    os.makedirs(folder, exist_ok=True)
    path, cfg_path = (os.path.join(folder, tag + ext) for ext in ('.jsonl', '.config.json'))

    # Only the settings that affect this run; resuming under different ones is an error.
    used = {k: cfg[k] for k in ('seed', 'model', 'prompt', 'decode')}
    used.update(method=method, params=cfg.get(method, {}))
    if dataset == 'gqa':
        from mmdiag.scoring import GQA_SCORING_PROTOCOL
        used['scoring_protocol'] = GQA_SCORING_PROTOCOL
    if facts is not None:
        facts = {i: f for i, f in facts.items() if i.startswith(dataset + '_')}
        used['facts'] = facts
        if not facts:
            return
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            if json.load(f) != used:
                raise SystemExit(f'{path} was produced with another config; use a new --tag or --out')
    else:
        with open(cfg_path, 'w') as f:
            json.dump(used, f, indent=2)

    done = set()
    if os.path.exists(path):
        with open(path) as f:
            done = {json.loads(line)['id'] for line in f}
    items = [it for it in load_items(dataset, limit, cfg['seed']) if it.id not in done]
    if facts is not None:
        items = [it for it in items if it.id in facts]
    print(f'[{dataset}/{tag}] {len(done)} done, {len(items)} to go')
    if not items:
        return

    seed_all(cfg['seed'])
    intervention = build(method, vlm, cfg)
    bs = cfg['decode']['batch_size']
    torch.cuda.reset_peak_memory_stats()
    try:
        with open(path, 'a') as f:
            for i in tqdm(range(0, len(items), bs), desc=f'{dataset}/{tag}'):
                batch = items[i:i + bs]
                prompts = [build_question(it, cfg['prompt'], facts and facts[it.id]) for it in batch]
                inputs = vlm.encode(prompts, [it.image for it in batch])
                t0 = time.time()
                outs = generate(vlm, inputs, intervention, prompts, [it.id for it in batch],
                                cfg['decode']['max_new_tokens'])
                sec = (time.time() - t0) / len(batch)
                for it, prompt, o in zip(batch, prompts, outs):
                    f.write(json.dumps({
                        'id': it.id, 'dataset': dataset, 'method': method, 'tag': tag,
                        'question': it.question, 'options': it.options, 'prompt': prompt,
                        'answer': it.answer, 'answer_type': it.answer_type,
                        'response': o['text'], **score(o['text'], it),
                        'n_tokens': o['n_tokens'], 'truncated': o['truncated'],
                        'sec': round(sec, 3), 'meta': it.meta}, ensure_ascii=False) + '\n')
                f.flush()
    finally:
        intervention.remove()
    print(f'[{dataset}/{tag}] peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', nargs='+', choices=list(DATASETS), required=True)
    ap.add_argument('--method', nargs='+', choices=list(METHODS), required=True)
    ap.add_argument('--limit', type=int, default=None, help='stratified subset size (default: all)')
    ap.add_argument('--batch-size', type=int, default=None)
    ap.add_argument('--config', default=None)
    ap.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='config overrides')
    ap.add_argument('--tag', default=None, help='output name (default: method name)')
    ap.add_argument('--out', default=None, help='default: results/, or results_facts/ with --facts')
    ap.add_argument('--facts', default=None, help='JSON {id: [fact, ...]}: run only these, facts first')
    args = ap.parse_args()
    facts = None
    if args.facts:
        with open(args.facts) as f:
            facts = json.load(f)
    args.out = args.out or os.path.join(ROOT, 'results_facts' if facts else 'results')
    if args.tag and len(args.method) > 1:
        ap.error('--tag needs a single --method')

    cfg = load_config(args.config, args.set)
    if args.batch_size:
        cfg['decode']['batch_size'] = args.batch_size
    vlm = VLM(cfg)
    for dataset in args.dataset:
        for method in args.method:
            run_one(vlm, cfg, dataset, method, args.limit, args.out, args.tag, facts)


if __name__ == '__main__':
    main()
