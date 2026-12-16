"""VTI: Visual and Textual Intervention (Liu et al., ICLR 2025). Ref: github.com/shengliu66/VTI

Directions are estimated once from demos (COCO images with a correct and a hallucinated caption)
and cached on disk:
  visual   mean features over randomly masked copies of an image  minus  features of the clean image
  textual  last-token state after the correct caption  minus  after the hallucinated caption
Each layer's MLP output x becomes  |x| * normalize(x/|x| + 0.1 * alpha * d/|d|).
"""
import hashlib
import io
import json
import os
import random
import urllib.request

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from ..config import ROOT
from .base import Intervention

DEMO_URL = ('https://raw.githubusercontent.com/shengliu66/VTI/HEAD/experiments/data/'
            'hallucination_vti_demos.jsonl')
COCO_URL = 'http://images.cocodataset.org/train2014/'
CACHE = os.path.join(ROOT, 'cache', 'vti')


def fetch(url, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
        with open(path + '.tmp', 'wb') as f:
            f.write(data)
        os.replace(path + '.tmp', path)
    with open(path, 'rb') as f:
        return f.read()


def load_demos(n, seed):
    rows = [json.loads(l) for l in
            fetch(DEMO_URL, os.path.join(CACHE, 'demos.jsonl')).decode().splitlines() if l.strip()]
    rows = random.Random(seed).sample(rows, n)
    for r in tqdm(rows, desc='VTI demo images'):
        raw = fetch(COCO_URL + r['image'], os.path.join(CACHE, 'coco', r['image']))
        r['pil'] = Image.open(io.BytesIO(raw)).convert('RGB')
    return rows


def principal_direction(diffs):
    """diffs (n_demos, layers, dim) -> (layers, dim): mean difference + first principal component."""
    x = diffs.flatten(1).float()
    mean = x.mean(0)
    u, _, vh = torch.linalg.svd(x - mean, full_matrices=False)
    sign = torch.sign(u[u[:, 0].abs().argmax(), 0])
    return (mean + sign * vh[0]).view(diffs.shape[1:])


def steer(x, direction, alpha):
    y = x.float()
    norm = y.norm(dim=-1, keepdim=True)
    d = F.normalize(direction, dim=-1)
    return (F.normalize(F.normalize(y, dim=-1) + 0.1 * alpha * d, dim=-1) * norm).to(x.dtype)


class VTI(Intervention):
    def __init__(self, vlm, params, seed):
        super().__init__(vlm, params, seed)
        self.handles = []
        dirs = self.directions()
        self._hook(vlm.vision_blocks, dirs['visual'], params['alpha_image'])
        self._hook(vlm.llm_layers, dirs['textual'], params['alpha_text'])

    def _hook(self, layers, directions, alpha):
        if alpha == 0:
            return
        assert len(layers) == len(directions)
        for layer, d in zip(layers, directions.to(self.vlm.device)):
            self.handles.append(layer.mlp.register_forward_hook(
                lambda module, args, out, d=d: steer(out, d, alpha)))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    # ---- direction estimation (always on the unmodified model) ----

    def directions(self):
        key = {k: self.p[k] for k in ('num_demos', 'num_trials', 'mask_ratio', 'demo_max_pixels')}
        key.update(model=self.vlm.cfg['model'], seed=self.seed)
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]
        path = os.path.join(CACHE, f'directions_{digest}.pt')
        if not os.path.exists(path):
            demos = load_demos(self.p['num_demos'], self.seed)
            with torch.inference_mode():
                out = {'visual': self._visual(demos).cpu(), 'textual': self._textual(demos).cpu()}
            torch.save(out, path + '.tmp')
            os.replace(path + '.tmp', path)
        return torch.load(path, weights_only=True)

    def _encode_demo(self, demo, caption=''):
        text = self.vlm.processor.apply_chat_template(
            [{'role': 'user', 'content': [{'type': 'image'},
                                          {'type': 'text', 'text': demo['question']}]}],
            tokenize=False, add_generation_prompt=True) + caption
        px = self.p['demo_max_pixels']
        return self.vlm.encode_texts([text], [demo['pil']], min_pixels=px // 4, max_pixels=px)

    def _visual(self, demos, chunk=5):
        """Token-averaged: Qwen's token count varies with resolution, so the official
        per-token-position direction is undefined here."""
        visual, feats = self.vlm.model.visual, []
        handles = [b.register_forward_hook(lambda m, a, o: feats.append(o)) for b in visual.blocks]

        def run(patches, grid):          # (copies, patches, dim) -> (copies, layers, hidden)
            feats.clear()
            visual(patches.flatten(0, 1).to(visual.dtype), grid_thw=grid.expand(len(patches), -1))
            return torch.stack([f.view(len(patches), -1, f.shape[-1]).float().mean(1)
                                for f in feats], 1)

        gen = torch.Generator().manual_seed(self.seed)
        diffs = []
        try:
            for demo in tqdm(demos, desc='VTI visual direction'):
                enc = self._encode_demo(demo)
                px, grid = enc['pixel_values'].float(), enc['image_grid_thw']
                n, n_mask = len(px), int(self.p['mask_ratio'] * len(px))
                # A masked patch is filled with the image's per-channel mean.
                fill = px.view(n, 3, -1).mean((0, 2)).repeat_interleave(px.shape[1] // 3)
                total, trials = 0, self.p['num_trials']
                for start in range(0, trials, chunk):
                    copies = px.repeat(min(chunk, trials - start), 1, 1)
                    for c in copies:
                        c[torch.randperm(n, generator=gen)[:n_mask].to(c.device)] = fill
                    total = total + run(copies, grid).sum(0)
                diffs.append(total / trials - run(px[None], grid)[0])
        finally:
            for h in handles:
                h.remove()
        return principal_direction(torch.stack(diffs))

    def _textual(self, demos):
        def last_states(demo, caption):
            enc = self._encode_demo(demo, caption)
            hs = self.vlm.model(**enc, output_hidden_states=True, use_cache=False).hidden_states
            return torch.stack([h[0, -1].float() for h in hs[1:]])

        return principal_direction(torch.stack([
            last_states(d, d['value']) - last_states(d, d['h_value'])
            for d in tqdm(demos, desc='VTI textual direction')]))
