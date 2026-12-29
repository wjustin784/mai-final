"""Benchmark loaders. Every dataset becomes a list of `Item`s with the same schema.

To add a dataset: write a function returning list[Item] and decorate it with @register('name').
"""
import io
import re
import zipfile
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from .config import stable_seed

LETTERS = 'ABCDEFGHIJ'
DATASETS = {}


@dataclass(frozen=True)
class ImageFile:
    """Local image, optionally inside a ZIP; opened only after question subsampling."""
    path: str
    member: str | None = None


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
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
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


@register('gqa')
def load_gqa():
    from .gqa import question_items
    return question_items()


@register('scenes_none')
def load_scenes_none():
    from .probe_data import scene_items
    return scene_items('none')


@register('scenes_correct')
def load_scenes_correct():
    from .probe_data import scene_items
    return scene_items('correct')


@register('scenes_wrong')
def load_scenes_wrong():
    from .probe_data import scene_items
    return scene_items('wrong')


@register('vlmbias')
def load_vlmbias():
    from .probe_data import vlmbias_items
    return vlmbias_items()


@register('vlmbias_original')
def load_vlmbias_original():
    from .probe_data import vlmbias_items
    return vlmbias_items(original=True)


def load_items(name, limit=None, seed=42):
    items = subsample(DATASETS[name](), limit, seed)
    # Keep each ZIP open once, and decode only the selected images.
    with ExitStack() as stack:
        archives = {}
        for it in items:
            if isinstance(it.image, bytes):   # encoded image, decoded only if selected
                it.image = to_image({'bytes': it.image})
            if not isinstance(it.image, ImageFile):
                continue
            ref = it.image
            if ref.member is None:
                with Image.open(ref.path) as image:
                    it.image = image.convert('RGB')
            else:
                if ref.path not in archives:
                    archives[ref.path] = stack.enter_context(zipfile.ZipFile(ref.path))
                archive = archives[ref.path]
                # Official archives and manually repacked archives use either layout.
                names = (ref.member, Path(ref.member).name)
                member = next((n for n in names if n in archive.NameToInfo), None)
                if member is None:
                    raise FileNotFoundError(f'{ref.member} not found in {ref.path}')
                with archive.open(member) as source, Image.open(source) as image:
                    it.image = image.convert('RGB')
    return items
