"""Items for the PAI / VCD probe experiments (docs/probe_experiment.md).

scenes_none | scenes_correct | scenes_wrong   same generated images and questions; only the text before the
                                              question differs (nothing, right description, one wrong count)
vlmbias | vlmbias_original                    counting questions of "Vision Language Models are Biased" (ICLR 2026)
                                              on altered images, and on the unaltered ones as a control
"""
import json
import os
import re

from .config import ROOT
from .data import ImageFile, Item

SCENES = os.path.join(ROOT, 'data', 'scenes')
DESCRIPTION_HEADER = 'Description of the image:'   # neutral on purpose: it does not claim to be right

VLMBIAS_REPO = 'anvo25/vlms-are-biased'
VLMBIAS_REVISION = 'a6ebd68831ee7299d85631c929fea5016c03863f'   # v2, 2026-11-10
PHOTO_TOPICS = ('Animals', 'Logos')


def load_scenes():
    with open(os.path.join(SCENES, 'scenes.json')) as f:
        return json.load(f)


def description(scene, condition):
    return DESCRIPTION_HEADER + '\n' + '\n'.join('- ' + l for l in scene[f'description_{condition}'])


def scene_items(condition):
    items = []
    for s in load_scenes():
        question = s['question']
        if condition != 'none':
            question = description(s, condition) + '\n\n' + question
        items.append(Item(
            id=s['id'], image=ImageFile(os.path.join(SCENES, s['image'])), question=question, options=[],
            answer=str(s['answer']), answer_type='number', stratum=s['clutter'],
            meta={'category': s['clutter'], 'difficulty': str(s['answer']), 'condition': condition,
                  'wrong_count': s['wrong_count'], 'n_same_color': s['n_same_color'],
                  'n_same_shape': s['n_same_shape']}))
    return items


def vlmbias_items(original=False):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    split = 'original' if original else 'main'
    path = hf_hub_download(VLMBIAS_REPO, f'data/v2/{split}-00000-of-00001.parquet', repo_type='dataset',
                           revision=VLMBIAS_REVISION)
    # One wording (Q1) and one resolution (768 px) per altered image. Optical illusions are yes/no questions
    # about equality, not counts, so they are left out.
    def wanted(r):
        return r['topic'] != 'Optical Illusion' and (
            r['type_of_question'] == 'Counting/Illusion' if original
            else r['type_of_question'] == 'Q1' and r['pixel'] == 768)

    # Read in small batches: loading the whole table at once takes more than 5 GB of memory.
    rows = (r for batch in pq.ParquetFile(path).iter_batches(batch_size=32, use_threads=False)
            for r in batch.to_pylist() if wanted(r))
    items = []
    for r in rows:
        question = re.sub(r'\s*Answer with a number in curly brackets.*$', '', r['prompt'], flags=re.S).strip()
        question = question.replace('How many legs do this animal have', 'How many legs does this animal have')
        items.append(Item(
            id=f"vlmbias_{r['ID']}", image=r['image']['bytes'], question=question, options=[],
            answer=str(r['ground_truth']).strip(), answer_type='number', stratum=r['sub_topic'],
            meta={'category': r['sub_topic'], 'difficulty': r['topic'],
                  'kind': 'photo' if r['topic'] in PHOTO_TOPICS else 'diagram',
                  'expected_bias': None if original else str(r['expected_bias']).strip()}))
    return items
