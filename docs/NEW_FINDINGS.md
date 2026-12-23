# New findings (start here)

2026-12-23 · What's new since the last commit (`99bf9b5`), the evidence behind each finding, and what the
poster still needs. Nothing here needed new model runs or judge calls: it re-analyses saved results.

## Where things are

| What | File |
|---|---|
| **Posters** (all three, build from `docs/poster/`) | `docs/poster/` |
| · Combined poster (procedure + interpretation), recommended base | `poster/poster_combined.tex`, `.pdf`, `_preview.png` |
| · Teammate's original (procedure-heavy) | `poster/poster.tex` (no PDF; see "Poster to-dos" for a one-line build fix) |
| · Insight-led alternative | `poster/poster_insights.tex`, `.pdf`, `_notes.md` |
| **Detailed new analysis, PAI and VCD vs baseline** | `docs/method_analysis_pai_vcd.md` |
| Scripts reproducing every number below | `scripts/method_analysis/` (`python3 <script>.py` from that folder) |
| Earlier results (accuracy, error types, sound/lucky, facts test) | `docs/results_summary.md` |
| Poster figures | `docs/figures/` (made by `python make_figures.py`) |

Build a poster: `cd docs/poster && pdflatex poster_combined.tex`.

## The story in four lines

1. **Accuracy hides churn.** Each method flips about 60–100 of 300 answers per benchmark, in both directions; only 18% of flips are soundly reasoned.
2. **PAI has a clear trade-off:** it describes the image on its own terms. It lists more of the scene and trusts its own reading over text describing the image. That breaks attribute-filtered counting and use of supplied facts.
3. **VCD barely engages on clean diagrams:** it mostly reshuffles near-tied word choices on uncertain questions. It acts more on natural photos.
4. **VTI:** our adaptation degrades the model (repetition, missed elements); we attribute this to calibration differences, not to VTI in general. Keep it short.

## New PAI findings

"Judge-free" means the number comes from answers or text matching, not an AI judge.

| Finding | Evidence | Judge-free? | Script |
|---|---|---|---|
| **Drops supplied facts, specifically** (not a paraphrasing habit) | 222 facts questions: fact content words reused 57% → 38% (p=2e-20); fact numbers 90% → 80% (p=2e-6); question words unchanged 56% → 55% (p=0.09) | Yes | `facts2.py` |
| **Still follows the question** | Key terms of the question (target shape, colour, direction) missing in 8/636 vs 2/636 | Yes | `terms.py` |
| **Describes more of the scene** | Names more shapes/colours/positions than baseline on all 3 benchmarks (p=1e-13, 2e-17, 0.01); longer answers (median +12–27%) | Yes | `desc.py`, `divergence.py` |
| **Lists shapes nobody asked about** | Do-You-See-Me counting: more non-target shapes than baseline on 57 questions, fewer on 5 (p=3e-12) | Yes | `inv.py` |
| **Breaks attribute-filtered counting** | "Count shapes of a colour": 1 fixed / 10 broken; "count concentric shapes": 2 / 11 | Yes | `catflip.py` |
| **Overcounts when it breaks** | Do-You-See-Me: 32 over vs 11 under (p=0.002); +1 overcounts 9 vs 3 on colour/shape | Yes | `cnt.py`, `inv.py` |
| **Gains are mostly unsound** | VisualPuzzles spatial 19 fixed / 6 broken, but sound-only flips are 6/8 for position/counting | Partly | `catflip.py`, `split.py` |
| **Side effect: language drift** | 10/900 answers switch into Chinese/Japanese/Korean vs 1 for baseline (p=0.012) | Yes | `style.py` |

Examples worth quoting (raw responses):
- *MathVision 427* (facts run): facts describe one layer with two cubes on top; PAI writes "by visually inspecting… Bottom layer: 6, Middle layer: 3, Top layer: 1", inventing a layer. Baseline follows the facts and gets it right.
- *Do-You-See-Me 1116*: "count blue triangles". PAI lists every shape, then "a red cross… we consider it a triangle for the count" → 2 (gold 1).
- *Do-You-See-Me 1519*: "count octagons". PAI adds every shape: 10 stars + 4 circles + 6 octagons + 1 = 21.

**Mechanism (consistent with the design, not yet measured):** PAI boosts attention to image tokens at every generated
token, so the model keeps describing the image, prefers its own visual reading over text that describes the same thing,
and mixes attributes when more objects are in play. The language drift likely comes from its no-image guidance.
The attention-only vs guidance-only ablation (E1 in the plan) would test this; Do-You-See-Me colour/shape plus
concentric counting (75 questions) is enough, and all measures above are automatic.

## New VCD findings

Predictions derived from its mechanism (score = 2 × clean − 1 × noised image), tested:

| Prediction | Result | Script |
|---|---|---|
| Acts only where top choices are near-tied → hits uncertain answers | **Confirmed:** breaks 20% of sound vs 47% of lucky baseline answers (p=3e-5); starts differing ~20 words in vs 4–7 for PAI | `fragility.py`, `divergence.py` |
| Acts more on natural photos than clean diagrams | **Confirmed:** VisualPuzzles photo puzzles diverge at 9.5 words vs 20 (p=0.002) | `vcd_photo.py` |
| Less hedging ("appears", "unclear") | **Confirmed on photos:** GQA 0.97 → 0.72 per 100 words (p=5e-7); diagrams rarely hedge | `vcd_predictions.py` |
| Fewer default "yes" answers (original paper's claim) | **Doesn't apply:** Qwen has no yes-bias (says yes 97 vs 101 gold) | `vcd_yesbias.py` |
| Better fine detail (digits, labels, small parts) | Not confirmed | `vcd_detail.py` |
| Fewer repetition loops | Not confirmed | `vcd_predictions.py` |

**Interpretation:** VCD only acts where noise changes the evidence. Our benchmarks are mostly clean diagrams that
survive this noise, so VCD reduces to reshuffling uncertain answers; the problem it was built for is absent in Qwen.
Test next: a noise-strength sweep on diagrams, or per-question clean-vs-noised disagreement.

## Correction to earlier numbers

The facts-test "PAI repeats 5% of the facts vs 27%" (word 4-grams) partly measures PAI's paraphrasing style:
PAI also restates the *question* less by that measure. Use **57% → 38% of fact content words** instead
(question words as a control stay at 56% → 55%).

## Poster to-dos

For whoever edits `docs/poster/poster_combined.tex`:

- [ ] Box 7: replace "it repeats only 5% of the given wording vs 27%" with the content-word numbers (57% → 38%, question words unchanged).
- [ ] Figure `fig6_facts_use.png`, right panel ("Facts repeated in the answer", 27/5/24/25%) uses the old 4-gram measure: regenerate it with content words (`make_figures.py`), or drop the panel.
- [ ] Box 8 (method by method): add PAI's scene-description pattern and filtered-counting breaks (1/10, 2/11, overcounts 32 vs 11); change VCD to "reshuffles uncertain answers; acts more on photos"; shorten VTI to an adaptation note.
- [ ] Consider a quoted example box for PAI (Do-You-See-Me 1116 or 1519).
- [ ] Teammate's `poster.tex` does not compile: in box 6, `\par}\\[2mm]` after the centred figure should be `\par}\vspace{2mm}`.

## Caveats to keep

- Everything comes from written answers; mechanisms are inferred, not measured.
- Subtype and soundness labels come from AI judges without human checks; the category results do not.
- Many tests were run: treat p near 0.05 as a lead. The main PAI results (p<1e-5) survive any correction.
- Settings are untuned LLaVA defaults on Qwen.
