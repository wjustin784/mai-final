"""Sanity checks on the real model (needs a 24 GB GPU):  python -m tests.check_gpu

1. our decode loop == HF generate() greedy (single item and left-padded batch)
2. each method at zero strength reproduces the baseline
3. each method at its default strength changes the next-token logits
4. remove() fully restores the model
"""
import copy

import torch

from mmdiag.config import load_config
from mmdiag.data import load_items
from mmdiag.decode import Branch, generate
from mmdiag.interventions import build
from mmdiag.model import VLM, build_question

N, STEPS = 4, 96
cfg = load_config()
vlm = VLM(cfg)
items = load_items('visualpuzzles', 2) + load_items('mathvision', 2)
prompts = [build_question(i, 'cot') for i in items]
ids = [i.id for i in items]


def inputs(sel=range(N)):
    return vlm.encode([prompts[i] for i in sel], [items[i].image for i in sel])


@torch.inference_mode()
def first_logits(iv):
    """Next-token logits as the decoder sees them after the prefill."""
    x = inputs()
    iv.begin(x)
    with iv.main_branch():
        out = Branch(vlm.model, x).prefill()
    other = iv.contrast_inputs(x, prompts, ids)
    return out if other is None else iv.combine(out, Branch(vlm.model, other).prefill())


def run(iv, sel=range(N)):
    return [o['text'] for o in generate(vlm, inputs(sel), iv, [prompts[i] for i in sel],
                                        [ids[i] for i in sel], STEPS)]


def hf(sel=range(N)):
    x = inputs(sel)
    with torch.inference_mode():
        out = vlm.model.generate(**x, do_sample=False, max_new_tokens=STEPS, repetition_penalty=1.0,
                                 temperature=None, top_p=None, top_k=None)
    return vlm.processor.batch_decode(out[:, x['input_ids'].shape[1]:], skip_special_tokens=True)


failures = []


def report(name, ok, info=''):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {info}", flush=True)
    if not ok:
        failures.append(name)


base = build('baseline', vlm, cfg)
ref, ref_logits = run(base), first_logits(base)
report('loop == HF generate (batch)', ref == hf())
report('loop == HF generate (single)', run(base, [0]) == hf([0]))

ZERO = {'pai': {'alpha': 0.0, 'gamma': 1.0}, 'vcd': {'alpha': 0.0},
        'vti': {'alpha_image': 0.0, 'alpha_text': 0.0}}
for name, zero in ZERO.items():
    c = copy.deepcopy(cfg)
    c[name].update(zero)
    iv = build(name, vlm, c)
    got, logits = run(iv), first_logits(iv)
    iv.remove()
    # Kernels differ slightly under bf16 (PAI computes the last row separately), so a rare late
    # token flip is tolerated, but the first-step distribution must match.
    keep = logits.isfinite()
    # The plausibility cutoff removes tokens even at zero strength: compare over the kept ones.
    target = ref_logits.masked_fill(~keep, float('-inf'))
    gap = (logits.softmax(-1) - target.softmax(-1)).abs().max().item()
    same = sum(a == b for a, b in zip(got, ref))
    report(f'{name} zero strength', gap < 0.05 and same >= N - 1,
           f'identical outputs {same}/{N}, max prob gap {gap:.4f}')

    iv = build(name, vlm, cfg)
    logits, out = first_logits(iv), run(iv)
    iv.remove()
    keep = logits.isfinite()
    delta = (logits.log_softmax(-1) - ref_logits.log_softmax(-1)).abs()[keep].mean().item()
    changed = sum(a != b for a, b in zip(out, ref))
    report(f'{name} default strength has an effect', delta > 1e-3 and changed > 0,
           f'mean |dlogp| {delta:.3f}, changed outputs {changed}/{N}')
    print('      sample:', repr(out[0][:200]))
    report(f'{name} removed cleanly', torch.equal(first_logits(base), ref_logits))

raise SystemExit(f'FAILED: {failures}' if failures else 0)
