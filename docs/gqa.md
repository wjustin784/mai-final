# Run GQA on another machine

This adds **official GQA v1.2 balanced validation** as `--dataset gqa`.
It uses natural photographs and short-answer questions. Ground-truth answers,
scene graphs, and semantic programs are **not added to the model prompt**.
Programs and question types are saved as diagnostic metadata in the results.

Official source and schema: https://cs.stanford.edu/people/dorarad/gqa/download.html

## 1. Install and download (run on your inference machine)

Use the same Python 3.11 / CUDA setup as the existing experiments:

```bash
pip install -r requirements.txt
bash scripts/download_gqa.sh
```

The download script gets these official files under the git-ignored `cache/gqa/`:

```text
https://downloads.cs.stanford.edu/nlp/data/gqa/questions1.2.zip
https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip
```

The questions archive is listed as about 1.4 GB by the official website; the full
images archive is large. You need the raw images, not precomputed visual features.
Check current archive sizes and available disk before starting if needed:

```bash
curl -I https://downloads.cs.stanford.edu/nlp/data/gqa/questions1.2.zip
curl -I https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip
df -h .
```

No archive extraction is required. The loader reads the balanced validation JSON
from the questions ZIP, samples question metadata, then opens only selected images.
If interrupted, rerun the download script: `.part` downloads resume, completed files
are reused. Existing files are assumed complete; if a local archive is corrupt,
move it aside before downloading again.

For data on another disk:

```bash
export GQA_ROOT=/path/to/datasets/gqa
bash scripts/download_gqa.sh "$GQA_ROOT"
```

Keep `GQA_ROOT` exported for all subsequent commands, including `show.py --image`
and error judging. Paths are not CLI `--set` overrides.
The loader also accepts an extracted `val_balanced_questions.json` and
`images/<imageId>.jpg` in that directory. If both image layouts exist, the
extracted `images/` directory takes precedence and must contain selected images.

## 2. Check the dataset before loading Qwen

```bash
python check_gqa.py --limit 100 --manifest cache/gqa/selection100.json
```

This opens the selected images, checks question counts, and prints category counts
and sample IDs. It does not access a GPU or load a model. The manifest records
which questions and images were selected; preserve it with the results.

## 3. Pilot: 100 questions × four conditions

```bash
python run.py --dataset gqa --method baseline pai vti vcd \
  --config configs/default.yaml --limit 100 --out results_gqa

python summarize.py --results results_gqa
python summarize.py --results results_gqa --by category
python show.py gqa --results results_gqa --method pai --fixed
```

This reuses the existing Qwen2.5-VL-7B model, prompt, greedy decoder, and method
settings, including VTI text strength 0.4. No new model config is needed.
If GPU memory is tight, add `--batch-size 2` **from the start** and keep it fixed
across all methods and resumes. The runner rejects config changes within a tag.

Results follow the existing schema:

```text
results_gqa/gqa/baseline.jsonl
results_gqa/gqa/baseline.config.json
results_gqa/gqa/pai.jsonl
results_gqa/gqa/vti.jsonl
results_gqa/gqa/vcd.jsonl
... matching .config.json files
```

Records include `id=gqa_<questionId>` and `meta.image_id`, semantic question
category, detailed types, semantic program, and program-step count.
`meta.difficulty` reports program length, not a validated difficulty label.

## 4. Extend to 300 using exactly the same settings

```bash
python check_gqa.py --limit 300 --manifest cache/gqa/selection300.json
python run.py --dataset gqa --method baseline pai vti vcd \
  --config configs/default.yaml --limit 300 --out results_gqa
python summarize.py --results results_gqa
```

Sampling uses the existing deterministic, nested, proportional sampling algorithm,
seed 42, stratified by GQA semantic question type. The first 100 are retained in
the first 300. Selection does not inspect accuracy. Sampling is by **question**;
several questions may share an image. This is the balanced validation subset,
not the full GQA test benchmark and not a subset guaranteed to contain crowds.
Question types are preserved so relation-heavy cases can be examined separately.

## 5. Extend an existing 300-question run to 600

Keep the same seed, settings, output directory, and four existing result files.
For the saved batch-size-2 experiments:

```bash
python check_gqa.py --limit 600 --manifest cache/gqa/selection600.json
python run.py --dataset gqa --method baseline pai vti vcd \
  --config configs/default.yaml --limit 600 --batch-size 2 --out results_gqa
```

Sampling is nested and the runner skips saved question IDs, appending 300 new
responses per method. It does not overwrite the first 300. A different config
causes a resume error. Preserve the selection manifest and return the four full
JSONL files and config files for scoring. Unknown new generations remain pending
Codex review; rerunning inference alone does not produce reviewed correctness.

## Scoring and current results

GQA now uses **`codex_answer_match_v1`**. Codex reviewed **all 2,400 saved
responses** (600 questions × baseline/PAI/VCD/VTI) for answer equivalence against
the question and reference. The earlier exact matcher rejected valid sentences;
the subsequent format-normalization rules still missed equivalent answers.
Both are superseded for GQA. The original three benchmarks retain their existing
scores and scorer; their mostly numeric/choice answers were not reassessed.

The frozen judgments, response SHA-256 hashes, policy, and borderline review notes
are in [labels/gqa_codex.json](../labels/gqa_codex.json). This records **answer
matching**, not error categories, image perception, or reasoning quality. It is
one assistant's review, without independent human validation, and is not the
complete official GQA evaluation suite.

- Accept equivalent wording: `at the bottom` matches `bottom`; a complete
  sentence can express the same short answer. Accept conventional synonyms,
  clear subtypes satisfying the reference, and singular/plural class wording
  when the question does not ask for a count.
- Preserve required specificity: `player` does **not** match `baseball player`.
  Preserve object identity, counts, polarity, attributes, and spatial relations.
- Judge the committed answer. Review the full response if its answer line is
  missing or internally contradictory. An explicit abstention, incompatible
  alternative, or extra distinct competing answer does not earn credit merely
  because it contains the reference word. Incidental reasoning is not graded.
- Borderlines (for example clothing synonyms, mixed color names, and implicit
  spatial answers) are documented in the manifest for later review.

| Method | Correct / 600 | Accuracy | Fixed | Broken | Net | McNemar p |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 393 | 65.5% | — | — | — | — |
| PAI | 387 | 64.5% | 37 | 43 | −6 | 0.576 |
| VCD | 376 | 62.7% | 32 | 49 | −17 | 0.0748 |
| VTI | 345 | 57.5% | 43 | 91 | −48 | 0.0000411 |

PAI and VCD have lower point accuracy without significant paired differences at
0.05. VTI declines by 8.0 percentage points; its paired p-value remains significant
after Holm correction across the 12 comparisons in four datasets (adjusted
p=0.000493). These tests condition on the saved Codex labels and do not measure
judgment uncertainty. The sample contains 574 unique images; question-level tests
may be optimistic when errors cluster by image. All four runs share question IDs,
references, prompts, and model/decode settings; GQA used batch size 2.

The first 300 judgments are unchanged. The additional 300 were reviewed with the
same policy on 2026-12-20; they share no question IDs with the first batch.

| Batch | Baseline | PAI (fixed / broken) | VCD (fixed / broken) | VTI (fixed / broken) |
|---|---:|---:|---:|---:|
| First 300 | 207/300 | 206/300 (17 / 18) | 197/300 (17 / 27) | 178/300 (18 / 47) |
| Added 300 | 186/300 | 181/300 (20 / 25) | 179/300 (15 / 22) | 167/300 (25 / 44) |

The new batch is descriptively harder for all four methods; this is not evidence
of a causal batch effect. We did not add error-type labels. Four VTI responses in
the added batch hit the 1,024-token limit. Three provide no unambiguous committed
answer; one repeatedly asserts a couch exists and earns credit for the existence
question. Truncation does not automatically determine correctness. Fourteen PAI
responses across both batches lack a standard final-answer line and were reviewed
from their full text. Borderline and truncated cases are documented in the
judgment manifest.

Apply these frozen judgments to the saved run files without model inference:

```bash
python rescore_gqa.py --results results_gqa
python summarize.py --results results_gqa
```

The migration validates coverage before writing, backs up originals once under
`results_gqa_original/gqa/`, and updates only GQA's scoring fields and config
protocol. Responses, prompts, references, and inference measurements are unchanged.
For this extension, incoming 600-question files are also preserved under
`results_gqa_600_original/gqa/`, and the prior scored 300 under
`results_gqa_300_codex/gqa/`. The original 300 backup is never overwritten.
Local `results_gqa/`, backups, and `results_review/` remain git-ignored; the
judgment manifest and migration code are tracked so another checkout can replay
these results against the same downloaded JSONL files.

**New inference outputs require new Codex review.** The runner does not invoke an
API: it looks up judgments by question ID, question, reference, and full-response
hash. Unknown outputs get `correct: null` and `scoring_status: pending`, with no
exact-match or heuristic fallback. Summary/pair/error tools exclude pending
responses. `rescore_gqa.py` refuses incomplete review coverage before any writes.
Review new responses and extend the manifest before reporting their accuracy.
Migrate old runs before resuming them because the config protocol changed.

The local `results_review/index.html` displays these Codex judgments directly,
with no scorer selector. The **GQA sample** filter shows all 600, the original
300, or the added 300. Original files remain available for provenance. Its
builder and statistics scripts can be rerun locally after migration.

## Offline loader tests

```bash
python -m unittest discover -s tests -p test_gqa.py -v
```

These use tiny generated image/JSON/ZIP fixtures and make no downloads or model calls.
