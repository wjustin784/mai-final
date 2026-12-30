"""Signals for the question "when can PAI / VCD help?" (docs/boundary_experiment.md, part 2). Forward passes only.

  python boundary.py [--limit 300] [--out runs_boundary/signals]

For each question of the three benchmarks, on the unmodified model:
  first   answer-only prompt: log-probability of the right answer minus the best other candidate, per branch
          (clean, attn = PAI's boost at the answer position, noimg, noise500)
  after   the same, after the baseline's own saved reasoning (results/<dataset>/baseline.jsonl)
  tokens  along the saved response: how much the image changes each next-token distribution (KL from the image-free
          prompt), the lead of the top token, and where VCD / PAI's guidance would choose another token
Candidates are the options' letters, the digits, or Yes / No; free-text answers get no `first` / `after`. For numbers only
the first character is compared (`partial` marks answers with more).
"""
import argparse
import json
import os
import re

import torch
from tqdm import tqdm

from mmdiag.config import ROOT, load_config, stable_seed
from mmdiag.data import load_items
from mmdiag.decode import Branch
from mmdiag.interventions import build
from mmdiag.interventions.pai import cfg_combine
from mmdiag.interventions.vcd import contrast, diffuse
from mmdiag.model import VLM, build_question
from probe import chat

DATASETS = ('visualpuzzles', 'doyouseeme', 'mathvision')
NOISE = 500
ANSWER_LINE = re.compile(r'(?im)^[ \t*_]*(?:final[ \t]+)?answer[ \t]*[*_]*[ \t]*[:\uff1a]')


def candidates(item):
    """(texts competing for the start of the answer, index of the right one), or None."""
    if item.answer_type == 'choice':
        return list(item.choices), item.choices.index(item.answer)
    if item.answer_type == 'number':
        texts = list('0123456789')
        return (texts, texts.index(item.answer[0])) if item.answer[0] in texts else None   # no negative answers
    if item.answer in ('Yes', 'No'):
        return ['Yes', 'No'], ['Yes', 'No'].index(item.answer)
    return None


def answer_start(tok, texts):
    """The prompt ending and the token ids that start each candidate, tokenised as the model writes "Answer: X"."""
    head = tok('Answer:', add_special_tokens=False)['input_ids']
    space = tok(' ', add_special_tokens=False)['input_ids']
    rows = [tok('Answer: ' + t, add_special_tokens=False)['input_ids'][len(head):] for t in texts]
    if all(r[:1] == space for r in rows):   # digits come after a separate space token
        return 'Answer: ', [r[1] for r in rows]
    return 'Answer:', [r[0] for r in rows]   # letters and words include the space


def reasoning(response):
    """The response up to its last "Answer:" line, or None if it has none."""
    hits = list(ANSWER_LINE.finditer(response))
    return response[:hits[-1].start()] if hits else None


class Hidden(Branch):
    """A branch whose prefill returns the last hidden states of all positions."""

    def _forward(self, embeds, position_ids):
        return self.model.model(inputs_embeds=embeds, position_ids=position_ids, attention_mask=self.mask,
                                use_cache=False).last_hidden_state


def noised(inputs, items, seed):
    """The image as VCD noises it for the same question."""
    chunks = inputs['pixel_values'].split(inputs['image_grid_thw'].prod(-1).tolist())
    return {**inputs, 'pixel_values': torch.cat([diffuse(c, NOISE, stable_seed(seed, it.id))
                                                 for c, it in zip(chunks, items)])}


def answer_margins(vlm, cfg, pai, items, prompts, starts):
    """Per item, {branch: log p(right) - best other candidate} right after `prompts` + `starts`."""
    tok = vlm.processor.tokenizer
    cands = [candidates(it) for it in items]
    use = [answer_start(tok, c[0]) for c in cands]
    texts = [chat(vlm, q, s + u[0]) for q, s, u in zip(prompts, starts, use)]
    inputs = vlm.encode_texts(texts, [it.image for it in items])
    blind = vlm.encode_texts([chat(vlm, q, s + u[0], image=False) for q, s, u in zip(prompts, starts, use)])
    logits = {'clean': Branch(vlm.model, inputs).prefill(), 'noimg': Branch(vlm.model, blind).prefill(),
              'noise500': Branch(vlm.model, noised(inputs, items, cfg['seed'])).prefill()}
    pai.begin(inputs)
    with pai.main_branch():
        logits['attn'] = Branch(vlm.model, inputs).prefill()
    out = []
    for i, ((texts_i, right), (_, ids)) in enumerate(zip(cands, use)):
        row = {}
        for name, v in logits.items():
            p = v[i].log_softmax(-1)[ids]
            others = torch.cat([p[:right], p[right + 1:]])
            row[name] = round((p[right] - others.max()).item(), 4)
        clean = logits['clean'][i].log_softmax(-1)
        row['choice'] = texts_i[clean[ids].argmax().item()]
        row['mass'] = round(clean[ids].exp().sum().item(), 4)   # near 0: the model wanted to write something else
        out.append(row)
    return out


def token_signals(vlm, cfg, item, prompt, response, chunk=128):
    """Teacher-forced pass over one saved response."""
    ids = vlm.processor.tokenizer(response, add_special_tokens=False)['input_ids']
    inputs = vlm.encode_texts([chat(vlm, prompt, response)], [item.image])
    blind = vlm.encode_texts([chat(vlm, prompt, response, image=False)])
    n = len(ids)
    if n < 2 or inputs['input_ids'][0, -n:].tolist() != ids or blind['input_ids'][0, -n:].tolist() != ids:
        return None
    hidden = [Hidden(vlm.model, x).prefill()[0, -n - 1:-1] for x in (inputs, blind, noised(inputs, [item], cfg['seed']))]
    out = {'match': 0, 'kl': [], 'lead': [], 'vcd': [], 'guidance': []}
    for a in range(0, n, chunk):
        clean, noimg, noise = (vlm.model.lm_head(h[a:a + chunk]).float() for h in hidden)
        top = clean.argmax(-1)
        lp, lq = clean.log_softmax(-1), noimg.log_softmax(-1)
        best = lp.topk(2, -1).values
        out['match'] += (top.cpu() == torch.tensor(ids[a:a + chunk])).sum().item()
        out['kl'] += [round(x, 2) for x in (lp.exp() * (lp - lq)).sum(-1).tolist()]
        out['lead'] += [round(x, 2) for x in (best[:, 0] - best[:, 1]).tolist()]
        v, p = cfg['vcd'], cfg['pai']
        for name, new in (('vcd', contrast(clean, noise, v['alpha'], v['beta'])),
                          ('guidance', cfg_combine(clean, noimg, p['gamma'], p['beta']))):
            out[name] += [a + k for k in (new.argmax(-1) != top).nonzero()[:, 0].tolist()]
    out['match'] = round(out['match'] / n, 4)   # near 1: the saved response is what this model writes
    return out


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.join(ROOT, 'runs_boundary', 'signals'))
    ap.add_argument('--results', default=os.path.join(ROOT, 'results'))
    ap.add_argument('--limit', type=int, default=300)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE')
    args = ap.parse_args()
    cfg = load_config(None, args.set)
    os.makedirs(args.out, exist_ok=True)
    vlm = VLM(cfg)
    pai = build('pai', vlm, cfg)
    for dataset in DATASETS:
        with open(os.path.join(args.results, dataset, 'baseline.jsonl')) as f:
            saved = {r['id']: r for r in map(json.loads, f)}
        path, done = os.path.join(args.out, dataset + '.jsonl'), set()
        if os.path.exists(path):
            with open(path) as f:
                done = {json.loads(line)['id'] for line in f}
        items = [it for it in load_items(dataset, args.limit, cfg['seed']) if it.id not in done and it.id in saved]
        with open(path, 'a') as f:
            for k in tqdm(range(0, len(items), args.batch_size), desc=f'boundary/{dataset}'):
                batch = items[k:k + args.batch_size]
                rows = {it.id: {'id': it.id, 'first': None, 'after': None,
                                'partial': it.answer_type == 'number' and len(it.answer) > 1} for it in batch}
                for it in batch:
                    assert build_question(it, cfg['prompt']) == saved[it.id]['prompt'], f'{it.id}: prompt changed'
                some = [it for it in batch if candidates(it)]
                if some:
                    for it, m in zip(some, answer_margins(vlm, cfg, pai, some, [build_question(i, 'direct') for i in some],
                                                          [''] * len(some))):
                        rows[it.id]['first'] = m
                some = [it for it in some if reasoning(saved[it.id]['response']) is not None]
                if some:
                    for it, m in zip(some, answer_margins(vlm, cfg, pai, some, [saved[i.id]['prompt'] for i in some],
                                                          [reasoning(saved[i.id]['response']) for i in some])):
                        rows[it.id]['after'] = m
                for it in batch:
                    rows[it.id]['tokens'] = token_signals(vlm, cfg, it, saved[it.id]['prompt'], saved[it.id]['response'])
                    f.write(json.dumps(rows[it.id]) + '\n')
                f.flush()
    pai.remove()


if __name__ == '__main__':
    main()
