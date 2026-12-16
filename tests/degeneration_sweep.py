"""How often does each method break the model's output? Used to pick a usable VTI strength for Qwen.

Runs on items OUTSIDE the first 300 of each dataset (what run_all.sh evaluates) and deliberately
does not report accuracy, so the strength is not tuned on benchmark scores.
  python -m tests.degeneration_sweep
"""
import copy
import zlib

from mmdiag.config import load_config
from mmdiag.data import load_items
from mmdiag.decode import generate
from mmdiag.interventions import build
from mmdiag.model import VLM, build_question


def looping(text):
    """Very compressible tail = repeated content."""
    tail = text[-600:].encode()
    return len(tail) >= 300 and len(zlib.compress(tail)) / len(tail) < 0.2


def main(per_dataset=24):
    cfg = load_config()
    vlm = VLM(cfg)
    items = [i for d in ('visualpuzzles', 'doyouseeme') for i in load_items(d)[300:300 + per_dataset]]
    bs = cfg['decode']['batch_size']
    grid = [('baseline', {}), ('pai', {}), ('vcd', {}), ('vti', {'alpha_text': 0.0})]
    grid += [('vti', {'alpha_text': a}) for a in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)]
    print('| method | override | hit token limit | looping | mean tokens |\n|---|---|---|---|---|')
    for name, override in grid:
        c = copy.deepcopy(cfg)
        if override:
            c[name].update(alpha_image=0.9, **override)
        iv = build(name, vlm, c)
        outs = []
        for b in range(0, len(items), bs):
            batch = items[b:b + bs]
            prompts = [build_question(i, 'cot') for i in batch]
            outs += generate(vlm, vlm.encode(prompts, [i.image for i in batch]), iv, prompts,
                             [i.id for i in batch], cfg['decode']['max_new_tokens'])
        iv.remove()
        n = len(outs)
        print(f"| {name} | {override or 'defaults'} | {sum(o['truncated'] for o in outs)}/{n} "
              f"| {sum(looping(o['text']) for o in outs)}/{n} "
              f"| {sum(o['n_tokens'] for o in outs) / n:.0f} |", flush=True)


if __name__ == '__main__':
    main()
