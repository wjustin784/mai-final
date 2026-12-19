"""Adopt the current GQA scorer on saved responses, without images, GPU, or APIs.

  python rescore_gqa.py --results results_gqa

Original files are backed up once under results_gqa_original/gqa/. Only the gqa/
subdirectory is processed; other benchmark files are never rewritten.
"""
import argparse
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

from mmdiag.scoring import GQA_SCORING_PROTOCOL, score


def rescore(results):
    folder = results / 'gqa'
    backup = results.with_name(results.name + '_original') / 'gqa'
    paths = sorted(folder.glob('*.jsonl'))
    if not paths:
        raise ValueError(f'No GQA JSONL files in {folder}')
    prepared = []
    for path in paths:
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        if not rows or any(r.get('dataset') != 'gqa' or not str(r.get('id', '')).startswith('gqa_') for r in rows):
            raise ValueError(f'Not a nonempty GQA run: {path}')
        if len(rows) != len({r['id'] for r in rows}):
            raise ValueError(f'Duplicate question IDs: {path}')
        new_rows = []
        for row in rows:
            item = SimpleNamespace(id=row['id'], question=row['question'], answer=row['answer'],
                                   answer_type=row['answer_type'], options=row['options'], choices='ABCDEFGHIJ')
            judged = score(row['response'], item)
            if judged['correct'] is None:
                raise ValueError(f'Codex review missing for {path.name}/{row["id"]}; no files changed')
            # Superseded heuristic fields are no longer part of the primary result.
            kept = {k: v for k, v in row.items()
                    if k != "normalization_rule" and not k.startswith("original_")}
            new_rows.append({**kept, **judged})
        config_path = path.with_suffix('.config.json')
        cfg = json.loads(config_path.read_text())
        if cfg.get('method') != rows[0]['method']:
            raise ValueError(f'Config method mismatch: {path}')
        cfg['scoring_protocol'] = GQA_SCORING_PROTOCOL
        prepared.append((path, rows, new_rows, config_path, cfg))
    # Validate every input before changing anything. Never replace an existing backup.
    backup.mkdir(parents=True, exist_ok=True)
    for path, old, new, config_path, cfg in prepared:
        for source in (path, config_path):
            target = backup / source.name
            if not target.exists():
                shutil.copy2(source, target)
        tmp = path.with_name(path.name + '.tmp')
        tmp.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in new))
        tmp.replace(path)
        tmp = config_path.with_name(config_path.name + '.tmp')
        tmp.write_text(json.dumps(cfg, indent=2) + '\n')
        tmp.replace(config_path)
        print(f'{path}: {sum(r["correct"] for r in old)} -> {sum(r["correct"] for r in new)} correct; '
              f'{sum(a["correct"] != b["correct"] for a,b in zip(old,new))} labels changed')
    print(f'Original backup: {backup}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', type=Path, default=Path(__file__).resolve().parent / 'results_gqa')
    args = ap.parse_args()
    rescore(args.results)


if __name__ == '__main__':
    main()
