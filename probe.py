"""Read PAI's and VCD's ingredients inside the model, without generating (docs/probe_experiment.md).

  python probe.py --out runs_probe/probe [--limit N]

Every question is asked with the "answer only" prompt and the reply is started with "Answer: ". One forward pass per
branch then gives the next-token log-probabilities of two competing answers:
  scenes_*   the right count vs the wrong count used in the wrong description
  vlmbias    the right count vs the count expected from prior knowledge (e.g. 4 legs)
Branches: clean | attn (PAI's attention boost) | noimg (PAI's image-free prompt) | noise500/700/900 (VCD's noised image).
Both methods add fixed multiples of these log-probabilities, so analyze_probe.py computes their effect on the margin
between the two answers exactly: PAI = 1.1 * attn - 0.1 * noimg, VCD = 2 * clean - noise. (If the answers share their
first digits, as 31 and 32 do, those digits are part of the prompt and the first digit that differs is compared.)

For clean and attn on the scenes, it also records where the answer position's attention goes, per layer (mean over
heads): image cells on target objects / on other objects / empty, the description's target line / other lines, and
the rest of the prompt.
Finished questions are skipped, so the command can be repeated after an interruption.
"""
import argparse
import json
import os

import torch
from tqdm import tqdm

from mmdiag.config import ROOT, load_config, stable_seed
from mmdiag.data import load_items
from mmdiag.decode import Branch
from mmdiag.interventions import build
from mmdiag.interventions.vcd import diffuse
from mmdiag.model import VLM, build_question
from mmdiag.probe_data import description, load_scenes

STEPS = (500, 700, 900)
REGIONS = ('image_target', 'image_other', 'image_empty', 'text_target', 'text_other', 'rest')
CELL = 28   # pixels per visual token side


def competing_tokens(tokenizer, right, rival):
    """(shared text to put in the prompt, token id for `right`, token id for `rival`) where the answers first differ."""
    end = tokenizer.convert_tokens_to_ids('<|im_end|>')
    a, b = (tokenizer('Answer: ' + s, add_special_tokens=False)['input_ids'] + [end] for s in (right, rival))
    k = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
    return tokenizer.decode(a[:k]), a[k], b[k]


def chat(vlm, question, start, image=True):
    content = [{'type': 'image'}] * image + [{'type': 'text', 'text': question}]
    return vlm.processor.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False,
                                             add_generation_prompt=True) + start


def cell_regions(objects, rows, cols):
    """Region of each visual token: covered by a target object, by another object (at least 25%), or empty."""
    out = []
    for i in range(rows * cols):
        x, y = i % cols * CELL, i // cols * CELL
        cover = {True: 0, False: 0}
        for o in objects:
            x0, y0, x1, y1 = o['box']
            cover[o['target']] += (max(0, min(x + CELL, x1) - max(x, x0)) * max(0, min(y + CELL, y1) - max(y, y0)))
        best = max(cover, key=cover.get)
        out.append('image_empty' if cover[best] < .25 * CELL ** 2 else 'image_target' if best else 'image_other')
    return out


def token_regions(vlm, text, ids, grid, scene, condition):
    """Region name of every token of one (left-padded) row; None for padding."""
    tok = vlm.processor.tokenizer
    tail = text.split('<|vision_end|>')[1]
    tail_ids = tok(tail, add_special_tokens=False)['input_ids']
    assert ids[-len(tail_ids):] == tail_ids, 'tokenisation of the prompt after the image does not match'
    spans = []
    if condition != 'none':
        desc = description(scene, condition)
        at = tail.index(desc)
        for k, line in enumerate(desc.split('\n')):
            name = 'text_target' if k == scene['target_line'] + 1 else 'text_other'   # line 0 is the header
            spans.append((at, at + len(line), name))
            at += len(line) + 1
    names, at = [], 0
    for i in tail_ids:   # the prompts are plain ASCII, so token strings line up with the text
        piece = tok.decode([i])
        assert tail.startswith(piece, at), (tail[at:at + 20], piece)
        names.append(next((n for a, b, n in spans if a <= at < b), 'rest'))
        at += len(piece)
    head = ['rest' if i != vlm.pad_id else None for i in ids[:-len(tail_ids)]]
    image = [k for k, i in enumerate(ids) if i == vlm.image_token_id]
    _, h, w = grid
    cells = cell_regions(scene['objects'], h // 2, w // 2)
    assert len(cells) == len(image), 'image was resized: boxes do not map to tokens'
    for k, name in zip(image, cells):
        head[k] = name
    return head + names


class Recorder:
    """Collects the answer position's attention per layer, summed by region."""

    def __init__(self, regions, device):
        self.index = torch.tensor([[REGIONS.index(n) if n else len(REGIONS) for n in r] for r in regions],
                                  device=device)
        self.layers = {}

    def __call__(self, layer, weights):   # weights: batch x heads x keys
        w = weights.mean(1)
        self.layers[layer] = torch.zeros(len(w), len(REGIONS) + 1, device=w.device).scatter_add_(1, self.index, w)

    def rows(self):
        x = torch.stack([self.layers[k] for k in sorted(self.layers)], 1).cpu()   # batch x layers x regions
        assert (x.sum(-1) - 1).abs().max() < 1e-2 and x[..., -1].abs().max() < 1e-3, 'attention does not sum to 1'
        return [{n: [round(v, 5) for v in r[:, j].tolist()] for j, n in enumerate(REGIONS)} for r in x]


@torch.inference_mode()
def probe_batch(vlm, cfg, pai, items, scenes, condition):
    tok = vlm.processor.tokenizer
    rivals = [it.meta['wrong_count'] if scenes else it.meta['expected_bias'] for it in items]
    pairs = [competing_tokens(tok, it.answer, str(r)) for it, r in zip(items, rivals)]
    prompts = [build_question(it, 'direct') for it in items]
    texts = [chat(vlm, q, p[0]) for q, p in zip(prompts, pairs)]
    inputs = vlm.encode_texts(texts, [it.image for it in items])
    pick = torch.tensor([p[1:] for p in pairs], device=vlm.device)
    logits, attention = {}, {}

    regions = None
    if scenes:
        regions = [token_regions(vlm, t, ids, grid, scenes[it.id], condition) for t, ids, grid, it in
                   zip(texts, inputs['input_ids'].tolist(), inputs['image_grid_thw'].tolist(), items)]
    pai.begin(inputs)
    for name, alpha in (('clean', 0.0), ('attn', cfg['pai']['alpha'])):
        pai.state.update(alpha=alpha, record=Recorder(regions, vlm.device) if regions else None)
        with pai.main_branch():
            logits[name] = Branch(vlm.model, inputs).prefill()
        if regions:
            attention[name] = pai.state['record'].rows()
    pai.state['record'] = None

    logits['noimg'] = Branch(vlm.model, vlm.encode_texts(
        [chat(vlm, q, p[0], image=False) for q, p in zip(prompts, pairs)])).prefill()
    chunks = inputs['pixel_values'].split(inputs['image_grid_thw'].prod(-1).tolist())
    for step in STEPS[:1] if scenes else STEPS:   # same noise as VCD draws for the same question
        noisy = torch.cat([diffuse(c, step, stable_seed(cfg['seed'], it.id)) for c, it in zip(chunks, items)])
        logits[f'noise{step}'] = Branch(vlm.model, {**inputs, 'pixel_values': noisy}).prefill()

    logp = {k: v.log_softmax(-1).gather(1, pick).tolist() for k, v in logits.items()}
    top = {k: v.argmax(-1).tolist() for k, v in logits.items()}
    return [{'id': it.id, 'answer': it.answer, 'rival': str(rivals[i]), 'start': pairs[i][0], 'meta': it.meta,
             'logp': {k: [round(x, 4) for x in v[i]] for k, v in logp.items()},   # [right, rival]
             'top': {k: tok.decode([v[i]]) for k, v in top.items()},
             **({'attention': {k: v[i] for k, v in attention.items()},
                 'n_tokens': {n: regions[i].count(n) for n in REGIONS}} if regions else {})}
            for i, it in enumerate(items)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.join(ROOT, 'runs_probe', 'probe'))
    ap.add_argument('--limit', type=int, default=None, help='per dataset; default: all scenes, 240 vlmbias')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE')
    args = ap.parse_args()
    cfg = load_config(None, args.set)
    os.makedirs(args.out, exist_ok=True)
    vlm = VLM(cfg)
    pai = build('pai', vlm, cfg)
    scenes = {s['id']: s for s in load_scenes()}
    for dataset in ('scenes_none', 'scenes_correct', 'scenes_wrong', 'vlmbias'):
        path = os.path.join(args.out, dataset + '.jsonl')
        done = set()
        if os.path.exists(path):
            with open(path) as f:
                done = {json.loads(line)['id'] for line in f}
        limit = args.limit or (240 if dataset == 'vlmbias' else None)
        items = [it for it in load_items(dataset, limit, cfg['seed']) if it.id not in done]
        is_scene = dataset.startswith('scenes')
        with open(path, 'a') as f:
            for i in tqdm(range(0, len(items), args.batch_size), desc=f'probe/{dataset}'):
                for row in probe_batch(vlm, cfg, pai, items[i:i + args.batch_size],
                                       scenes if is_scene else None, dataset.split('_')[-1]):
                    f.write(json.dumps(row) + '\n')
                f.flush()
    pai.remove()


if __name__ == '__main__':
    main()
