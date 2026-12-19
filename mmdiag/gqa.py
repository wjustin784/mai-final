"""Official GQA v1.2 balanced validation questions, from local JSON/ZIP files.

No network access. Set GQA_ROOT to the directory containing questions1.2.zip
(or val_balanced_questions.json) and images.zip (or an extracted images/ directory).
"""
import json
import os
import zipfile
from pathlib import Path

from .config import ROOT
from .data import ImageFile, Item, is_number


def question_items():
    root = Path(os.environ.get('GQA_ROOT', str(Path(ROOT) / 'cache' / 'gqa'))).expanduser()
    filename = 'val_balanced_questions.json'
    json_path, archive_path = root / filename, root / 'questions1.2.zip'
    if json_path.exists():
        with json_path.open() as f:
            rows = json.load(f)
    elif archive_path.exists():
        with zipfile.ZipFile(archive_path) as archive:
            matches = [n for n in archive.namelist() if Path(n).name == filename]
            if len(matches) != 1:
                raise ValueError(f'Expected one {filename} in {archive_path}; found {len(matches)}')
            with archive.open(matches[0]) as f:
                rows = json.load(f)
    else:
        raise FileNotFoundError(f'GQA questions missing in {root}. See docs/gqa.md for downloads.')
    if not isinstance(rows, dict):
        raise ValueError('GQA questions must be a dictionary keyed by question ID')
    images_dir, images_zip = root / 'images', root / 'images.zip'
    if not images_dir.is_dir() and not images_zip.is_file():
        raise FileNotFoundError(f'Expected {images_dir} or {images_zip}. See docs/gqa.md.')

    items = []
    for qid, row in rows.items():
        if not row.get('isBalanced', True):
            continue
        if 'answer' not in row or row['answer'] is None:
            raise ValueError(f'GQA {qid} has no answer; use labeled balanced validation, not test.')
        image_id = str(row['imageId'])
        if '/' in image_id or '\\' in image_id or image_id in ('.', '..'):
            raise ValueError(f'Invalid GQA image ID: {image_id!r}')
        answer, question = str(row['answer']).strip(), row['question'].strip()
        if not answer or not question:
            raise ValueError(f'GQA {qid} has an empty question or answer')
        types = row.get('types') or {}
        program = row.get('semantic') or []
        category = types.get('semantic') or 'unknown'
        local_image = images_dir / f'{image_id}.jpg'
        image = (ImageFile(str(local_image)) if images_dir.is_dir()
                 else ImageFile(str(images_zip), f'images/{image_id}.jpg'))
        items.append(Item(
            id=f'gqa_{qid}', image=image, question=question, options=[], answer=answer,
            answer_type='number' if is_number(answer) else 'text', stratum=category,
            meta={'category': category, 'difficulty': f'{len(program)}_program_steps',
                  'split': 'val_balanced', 'version': '1.2', 'question_id': str(qid),
                  'image_id': image_id, 'types': types, 'semantic': program,
                  'n_program_steps': len(program)}))
    if not items:
        raise ValueError('No labeled balanced GQA validation questions found')
    return items
