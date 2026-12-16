"""Benchmark loaders. Every dataset becomes a list of `Item`s with the same schema.

To add a dataset: write a function returning list[Item] and decorate it with @register('name').
"""
import io
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

from .config import stable_seed

LETTERS = 'ABCDEFGHIJ'
DATASETS = {}


@dataclass
class Item:
    id: str
    image: Any                # PIL.Image, RGB
    question: str
    options: list             # option texts; [] if open-ended or if the options are drawn in the image
    answer: str
    answer_type: str          # choice | number | text
    stratum: str              # used for stratified subsampling
    choices: str = ''         # valid letters for answer_type == 'choice'
    meta: dict = field(default_factory=dict)


def register(name):
    def deco(fn):
        DATASETS[name] = fn
        return fn
    return deco


def is_number(s):
    return re.fullmatch(r'-?\d+(\.\d+)?', s.strip()) is not None


def read_parquet(repo, filename):
    """Rows of one parquet file on the HF Hub (read directly, so `datasets` is not required)."""
    return pq.read_table(hf_hub_download(repo, filename, repo_type='dataset')).to_pylist()


def to_image(cell):
    return Image.open(io.BytesIO(cell['bytes'])).convert('RGB')


@register('visualpuzzles')
def load_visualpuzzles():
    items = []
    for r in read_parquet('neulab/VisualPuzzles', 'data/train-00000-of-00001.parquet'):
        items.append(Item(
            id=f"visualpuzzles_{r['id']}", image=to_image(r['image']),
            question=r['question'].strip(), options=list(r['options'] or []),
            answer=r['answer'].strip(), answer_type='choice', choices='ABCD', stratum=r['category'],
            meta={'category': r['category'], 'difficulty': r['difficulty']}))
    return items


# Output-format instructions inside the questions would contradict our shared prompt template.
_DYSM_FORMAT = re.compile(
    r'\s*(Respond with only a number\.|Respond as follows: Option <.*?>\.?'
    r'|Please respond with only the letter\(s\) you see\.)', re.S)


@register('doyouseeme')
def load_doyouseeme():
    items = []
    for i, r in enumerate(read_parquet('microsoft/Do-You-See-Me',
                                       'data/train-00000-of-00001.parquet')):
        ans, q = str(r['answer']).strip(), r['question'].strip()
        clean = _DYSM_FORMAT.sub('', q).strip()
        if 'Respond as follows: Option' in q:
            clean += ' Answer with the option number (1, 2, 3, or 4).'
        items.append(Item(
            id=f'doyouseeme_{i}', image=to_image(r['image']), question=clean, options=[],
            answer=ans, answer_type='number' if is_number(ans) else 'text', stratum=r['dataset_id'],
            meta={'category': r['dataset_id'], 'difficulty': r['sweep'], 'original_question': q}))
    return items


@register('mathvision')
def load_mathvision():
    items = []
    for r in read_parquet('MathLLMs/MathVision',
                          'data/testmini-00000-of-00001-f8ff70fcb2f29b1d.parquet'):
        opts, ans = list(r['options'] or []), str(r['answer']).strip()
        if [re.sub(r'[()]', '', o) for o in opts] == list(LETTERS[:len(opts)]):
            choices, opts = LETTERS[:len(opts)], []   # the real options are drawn in the image
            if not choices and re.fullmatch('[A-E]', ans):
                choices = 'ABCDE'                     # one item forgets to list its A-E options
        else:
            choices = LETTERS[:len(opts)]
        kind = 'choice' if choices else 'number' if is_number(ans) else 'text'
        # Multi-image questions ship as one merged picture with "<imageN>:" printed on each part, so
        # the tags are kept there. With a single image the tag carries no information.
        question = r['question'].strip()
        if len(set(re.findall(r'<image\d+>', question + ' '.join(opts)))) <= 1:
            question = re.sub(r'\s*<image\d+>', ' ', question).strip()
        items.append(Item(
            id=f"mathvision_{r['id']}", image=to_image(r['decoded_image']),
            question=question, options=opts, answer=ans, answer_type=kind, choices=choices,
            stratum=r['subject'],
            meta={'category': r['subject'], 'difficulty': str(r['level']),
                  'original_question': r['question']}))
    return items


def subsample(items, limit, seed):
    """Proportional stratified order, cut at `limit`.

    Deterministic and nested: the first 50 items are a subset of the first 300, so a run can be
    extended later by raising --limit.
    """
    groups = defaultdict(list)
    for it in items:
        groups[it.stratum].append(it)
    keyed = []
    for g in groups.values():
        g = sorted(g, key=lambda it: stable_seed(seed, it.id))
        keyed += [((k + 0.5) / len(g), stable_seed(seed, it.id), it) for k, it in enumerate(g)]
    keyed.sort(key=lambda t: t[:2])
    return [it for *_, it in keyed][:limit]


def load_items(name, limit=None, seed=42):
    return subsample(DATASETS[name](), limit, seed)
