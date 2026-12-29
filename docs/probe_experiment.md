# PAI / VCD probe experiments: design and development log

Started 2026-12-29. If a session is lost, read this file first: it holds the design, the state and what is left.

## Why

The report shows *what* PAI and VCD change in written answers, not *why*. More questions from the same benchmarks
would only tighten those numbers, and GQA's reference answers are debatable. So these data are built to test
predictions, with exact answers and no AI judge.

- **PAI, claim to test:** it does not see better; it moves trust from text to image. So it should help when the text
  is wrong and hurt when the text is right.
- **VCD, claim to test:** it should reduce answers from prior knowledge, provided the noised image really leans more
  to the prior than the clean one.

## Predictions (written before any model run)

| # | Prediction | Measured by |
|---|---|---|
| P1 (main) | PAI minus baseline is higher with the wrong text than with the right text | difference in differences over 180 scenes, sign-flip test |
| P2 | With the wrong text, PAI gives the text's number less often than baseline | paired counts, McNemar |
| P3 | Without text, PAI is about equal to baseline, worse with more clutter, and errs by counting too many | accuracy by clutter, direction of errors |
| P4 | The attention boost, not the guidance, makes PAI drop supplied facts | attention-only vs guidance-only, on scenes and on the 222 facts questions |
| P5 | PAI moves the answer position's attention from the description to the image | attention shares (probe) |
| V1 | On altered images, VCD gives fewer prior answers and more right ones | VLMBias, McNemar |
| V2 | V1's premise: the noised image leans more to the prior answer, more so on photos than on diagrams | margins (probe) |
| V3 | More noise makes VCD act earlier and more strongly | noise steps 500 / 700 / 900 (signal variance kept .75 / .35 / .13) |

A failed prediction is a result too. In particular, if V2 fails, VCD has nothing to correct on Qwen, which would
explain why it only reshuffles answers.

## Data

**Scenes** (`make_scenes.py`, committed in `data/scenes/`): 180 white 672 x 672 images (exactly 24 x 24 visual tokens)
of coloured shapes, 60 per clutter level (6 / 16 / 28 distractors). Question: "How many blue triangles are in the
image?", answers 3-8, balanced. Three conditions on the same images: no text; a correct description; the same
description with only the target's count changed by 2 (up and down balanced). The header is the neutral
"Description of the image:", so the prompt never claims that a wrong text is right.

**VLMBias** (`anvo25/vlms-are-biased`, ICLR 2026, MIT; downloads by itself, about 570 MB, revision pinned):
240 counting questions on altered images (five-legged animals, chess boards with a piece missing) and 120 on unaltered
images as a control. One wording and one resolution per image. Optical illusions are left out (not counts).
The control matters: a method that just adds one to every count would look good on altered images alone.

## Runs

| Part | Runs |
|---|---|
| Scenes, 180 x 3 conditions | baseline, PAI, PAI attention-only, PAI guidance-only, VCD |
| VLMBias altered, 240 | baseline, PAI, VCD at noise 500 / 700 / 900 |
| VLMBias unaltered, 120 | baseline, PAI, VCD |
| 222 facts questions (existing) | PAI attention-only and guidance-only; compared with the saved baseline and PAI |
| Probe (`probe.py`, no generation) | answer margins and attention, all scenes and the 240 altered images |

Prompt, decoding and method settings are those of the main results.

## On the GPU machine

```bash
git fetch && git checkout probe-experiment && git pull
pip install -r requirements.txt      # only if the environment is new
bash run_probe.sh quick              # a few questions of everything; look at runs_probe_quick/tables.md
bash run_probe.sh                    # full run; repeat the same command after an interruption
git add runs_probe && git commit -m "Probe experiment results" && git push
```

Expected time on the RTX 3090: roughly 7-8 hours, extrapolated from the seconds per question of earlier runs (scenes 4 h,
VLMBias 2.5 h, facts 1 h). The probe and the main comparisons run first, so partial results are already useful.

## Files

| File | Role |
|---|---|
| `make_scenes.py` | scene generator (already run) |
| `mmdiag/probe_data.py`, `mmdiag/data.py` | loaders for the five new dataset names |
| `probe.py` | margins and attention |
| `mmdiag/interventions/pai.py` | one optional logging hook added; off in normal runs |
| `run_probe.sh` | runs everything, resumable |
| `analyze_probe.py` | all tables, written to `runs_probe/tables.md` |
| `tests/test_probe.py` | data and statistics tests, no GPU |

## Limits to keep in mind

- One model, untuned LLaVA settings, simple synthetic scenes.
- If baseline without text is near 0% or 100%, P1 loses power: read the clutter levels.
- The probe uses the answer-only prompt, so it measures the first impression, not the answer after reasoning.
- Attention shares show where the model looks, not proof of what causes the answer. P4's ablation is the causal part.
- Image-vs-text conflict tests exist in the literature; check related work before claiming novelty.

## Development log

- **2026-12-29** Pulled `64c063c` (final report). Chose the design above. Checked VLMBias's real rows: v2 changes only
  the optical illusions, which we do not use.
- **2026-12-29** Wrote the generator, loaders, probe, analysis, runner and tests. Looked at sample scenes and altered
  images by eye: fine. Checked that the saved facts runs used the same settings and `facts/facts_all.json`.
- **2026-12-29** The session was cut off during the first end-to-end test (tiny random Qwen model on CPU). Code
  survived; the test environment did not and is being rebuilt. Nothing had been tested end to end at this point.
- **2026-12-29** Second cut-off, again while VLMBias was loading with other test processes running (WSL has 7 GB).
  Likely cause: memory, not proven. Fix: the loader now decodes only the selected images. Local tests run one at a time.
  Test environment: `~/.cache/mai-probe-test/` (CPU torch and a tiny random Qwen; safe to delete afterwards).
- **2026-12-29** Confirmed: VLMBias loading took more than 5 GB. Now streamed in batches: 1.2 GB peak, 3 s, same 240 + 120 items.
- **2026-12-29** Probe checked on a tiny model: margins equal an independent decode, attention regions map to the right text and shapes. 8 new tests pass. Next: `run_probe.sh quick` end to end.
- **2026-12-29** Third cut-off. Resume after an interruption works. Real cause found: on CPU, 8 photos per batch need a vision
  attention mask of about 30k x 30k. This is a laptop limit only (the GPU ran 8 larger images at 19 GB peak). Local tests now
  use batches of 2 and a memory cap.
- **2026-12-29** 42 existing tests pass. Quick run passed every stage up to the facts runs; those need images shrunk in the local test (CPU memory).
- **2026-12-29** `run_probe.sh quick` passes end to end on the tiny model, including resume. Next: planted-effect check of the tables, then commit.
- **2026-12-29** Planted-effect check passes (the tables recover a fake "PAI ignores text" and "VCD lowers prior answers").
  Works without the judge packages. Pushed on branch `probe-experiment`. **Left:** GPU run, then analyse `runs_probe/`.
  Not verified yet: real Qwen output, GPU memory and time of the new parts.
