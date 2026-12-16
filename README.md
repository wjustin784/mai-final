# Which failures do multimodal interventions actually fix?

Baseline + three inference-time interventions (PAI, VTI, VCD) on one shared backbone,
Qwen2.5-VL-7B-Instruct, over three benchmarks. Covers data, model and interventions.
LLM-based error classification is **not** implemented yet; the output files already hold what it needs.

## Run

```bash
pip install -r requirements.txt           # Python 3.11, one 24 GB GPU
python -m unittest tests.test_cpu         # no GPU needed
python -m tests.check_gpu                 # checks on the real model

bash run_all.sh 300                       # 3 datasets x 4 methods, 300 questions each
python run.py --dataset mathvision --method baseline pai --limit 50
python run.py --dataset mathvision --method vcd --set vcd.alpha=0.5 --tag vcd_a0.5
python summarize.py --by category
```

Models and data download automatically. Re-running a command resumes it. `--limit` takes a
proportional stratified subset, and smaller limits are subsets of larger ones, so a run can be extended.

## Layout

| File | Content |
|---|---|
| `configs/default.yaml` | all settings; override with `--set a.b=value` |
| `mmdiag/data.py` | dataset loaders -> common `Item`; add one with `@register('name')` |
| `mmdiag/model.py` | model loading, prompt templates, batching |
| `mmdiag/decode.py` | the greedy decoding loop every method shares |
| `mmdiag/interventions/` | `base.py` (= baseline), `pai.py`, `vti.py`, `vcd.py` |
| `mmdiag/scoring.py` | rule-based answer extraction and matching |
| `run.py`, `summarize.py` | run; accuracy + fixed/broken table |
| `rescore.py` | re-apply scoring to saved responses without the GPU |

## Datasets

| Name | Source | Size | Axis |
|---|---|---|---|
| `visualpuzzles` | neulab/VisualPuzzles | 1168 | mixed reasoning |
| `doyouseeme` | microsoft/Do-You-See-Me | 2613 | pure perception (See) |
| `mathvision` | MathLLMs/MathVision, testmini | 304 | visual math |

Not included: RD-Bench (the paper only says it will be released; no download found) and VisualFLIP
(its Hugging Face repo refuses anonymous access). Checked 2026-12-16.

**Do-You-See-Me has skewed answers.** All 80 `3D_visual_form_constancy` items are "No", and 358 of 408
`color_and_shape_disambiguation` items are "1". `summarize.py` prints the accuracy of always guessing
the most common answer per category; compare against it before calling a gain "better perception".

## Methods

| | What it does | Defaults |
|---|---|---|
| PAI | raises last-position attention scores on image tokens, plus guidance against the image-free prompt | alpha 0.2, gamma 1.1, layers 2 to last |
| VTI | shifts MLP outputs of the vision encoder and LLM along precomputed directions | alpha 0.9 image / **0.4 text**, 50 demos |
| VCD | contrasts with logits from a diffusion-noised image | alpha 1, beta 0.1, step 500 |

These are re-implementations for Qwen. Differences from the official code to mention in the report:

- Hyperparameters are the authors' LLaVA-1.5 defaults, **not tuned for Qwen**, with one exception:
  **VTI `alpha_text` is 0.4 instead of 0.9**. At 0.9 Qwen's output collapses into repetition. Rule used:
  keep the default unless output degenerates, then take the largest strength that does not. It was
  applied on 48 items outside the evaluated 300 per dataset, without looking at accuracy
  (`python -m tests.degeneration_sweep`). Answers that hit the 1024-token limit:

  | baseline | PAI | VCD | VTI 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
  |---|---|---|---|---|---|---|---|---|---|
  | 1/48 | 1/48 | 2/48 | 1/48 | 2/48 | 7/48 | 18/48 | 36/48 | 44/48 | 48/48 |

  A random direction at 0.9 does not collapse the output (12-item check), so the cause is the estimated
  direction at that strength, not steering as such.
- Every method decodes greedily with no repetition penalty (VCD's official script samples, VTI's uses
  beam search, and Qwen's own generation config sets a repetition penalty).
- VTI visual directions are averaged over tokens. The official ones are per token position, which is
  undefined when the number of image tokens varies.
- VTI textual directions come from the unmodified model; the official script computes them with the
  visual steering already on.
- VCD noise is shared by the two identical temporal frames Qwen builds from a still image.
- PAI has two parts. `--set pai.use_cfg=false` isolates the attention part.

## Output

`results/<dataset>/<tag>.jsonl`, one line per question: `question`, `options`, `prompt`, `answer`,
full `response`, `extracted` (null if unparseable), `correct`, `truncated`, `n_tokens`, `sec`, `meta`.
Get the image back by id: `{it.id: it for it in mmdiag.data.load_items('mathvision')}[id].image`.

`truncated` answers hit the token limit and count as wrong; look at that column before comparing accuracy.
