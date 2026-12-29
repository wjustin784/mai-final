# When can PAI / VCD help at all? Design and development log

Started 2026-12-29. Runs next to the probe experiment (`docs/probe_experiment.md`), which stays unchanged.

## Why

"PAI looks more at the image" restates its design. The useful question is **which questions such a method can fix**, on
general visual tasks. The saved 900 answers (VisualPuzzles, Do-You-See-Me, MathVision) already show that PAI, VCD and VTI
flip largely the same questions (Do-You-See-Me: VCD breaks 52% of the answers PAI broke, 13% of the others), and that a
move off a wrong option is right 22-44% of the time, where a random other option would give 25-33%. We never
measured how much a *harmless* change flips, so a count like "53 fixed, 39 broken" cannot be interpreted.

## Part 1: noise floor (generation, same 900 questions)

| Run | What changes |
|---|---|
| `reworded` | the instruction says the same in other words |
| `sample1`, `sample2` | no method; a random draw among the tokens PAI and VCD may choose from (at least 0.1 x the top probability) |

- **N1.** If PAI / VCD only reroll answers, they fix and break as the controls do.
- **N2.** Questions whose answer survives all three controls are *stable*. Flips there are real effects of a method.
  Which categories they fall in is the judge-free map of what the method changes.

## Part 2: signals (`boundary.py`, forward passes only)

Per question, from the unmodified model, PAI's boosted attention, the image-free prompt and VCD's noised image:

- **lean:** is the right answer ahead when the model answers at once, and again after its own saved reasoning?
- **image push:** how much the image raises the right answer over the image-free prompt;
- **uncertainty:** near-ties along the saved answer, and where VCD or PAI's guidance would change the next token.

- **B1 (boundary).** Among baseline's wrong answers, PAI / VCD beat the controls only where the model leans right or the
  image pushes to the right answer, that is, where the evidence is there but overridden. Elsewhere they equal the noise floor.
- **B2.** By the time the answer is written, the reasoning text has fixed it: the image matters early and hardly at the end.

These groups use the right answer, so they explain results; they are not a rule one could apply in practice. Uncertainty
does not use it. If B1 fails, the conclusion is that no boundary was found with these signals.

## Development log

- **2026-12-29** Design written before any run. Code in progress.
- **2026-12-29** Code written: `mmdiag/interventions/sample.py`, `boundary.py`, `analyze_boundary.py`, `run_boundary.sh`, tests. Next: test on the tiny CPU model.
- **2026-12-29** Tested on the tiny CPU model: all parts run and resume; token signals equal step-by-step decoding; margins equal
  an independent computation; earlier probe outputs still resume after this change. A biased p-value in the group table was
  replaced by a bootstrap interval. **Left:** GPU run, then analyse `runs_boundary/`. Not verified: real Qwen output and time.

## On the GPU machine

```bash
git pull                              # safe while run_probe.sh is running: it changes none of its settings
bash run_boundary.sh quick            # look at runs_boundary_quick/tables.md; tokens reproduced should be near 100%
CUDA_VISIBLE_DEVICES=1 bash run_boundary.sh all      # or one part per GPU, then: bash run_boundary.sh tables
git add runs_boundary && git commit -m "Boundary experiment results" && git push
```
