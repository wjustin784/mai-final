# PAI and VCD against baseline: what the raw responses show

2026-12-23 · Analysis of existing saved results only: no new inference and no new judge calls.
VTI is left out on purpose (likely a tuning/adaptation problem, see `intervention_audit.md`).
Scripts: `scripts/method_analysis/` (run any of them with `python3 <script>.py` from that folder).

## Bottom line

- **PAI has a consistent, interpretable signature.** It makes the model describe the image on its own
  terms: it lists more of the scene, and it replaces a description it is *given* with its own reading.
  This helps on some completeness and spatial puzzles, and breaks attribute-filtered counting
  ("count the blue triangles") through shape/colour mix-ups. Several pieces are strongly significant
  and judge-free.
- **VCD changes answers about as often as PAI, but in no consistent direction.** Predictions from its
  mechanism explain why: it only acts where noise changes the evidence. On our clean diagrams that is
  rare, so it mostly reshuffles near-tied tokens on uncertain questions (sparing sound answers). On
  natural photos it acts earlier and cuts hedging. The yes-bias it was built for is absent in Qwen.
- **One correction to earlier work:** PAI's "5% vs 27%" fact overlap (word 4-grams) partly reflects a
  general paraphrasing style. A paraphrase-robust measure still shows a large, specific effect
  (below). Use the new numbers on the poster.

## PAI

### 1. It discounts supplied facts, and this is not just paraphrasing (robust, judge-free)

PAI restates the *question* less too when measured with word 3-grams (all three benchmarks, paired
p≈1e-9 to 1e-12), so n-gram overlap partly measures style. With content words, the question is used
equally, but the facts are not:

| 222 facts questions | Baseline | PAI | Paired sign test |
|---|---|---|---|
| Fact content words (not in the question) that appear in the answer | 57% | 38% | 38 higher / 167 lower, p=2e-20 |
| Fact numbers (not in question or options) that appear | 90% | 80% | 6 / 37, p=2e-6 |
| Question content words (style control) | 56% | 55% | 65 / 87, p=0.09 |

VCD shows no difference on any of these (55%, 89%, 57%).
PAI also still mentions the question's key terms (target shape, colour, direction): 8 of 636 missing
vs 2 for baseline. So PAI follows the *task*; it drops the *description of the image*.

### 2. It re-describes the scene itself (robust, judge-free)

- **Without facts it names more visual things** (shapes, colours, positions) than baseline on all three
  benchmarks: VisualPuzzles 160 more / 53 fewer (p=1e-13), Do-You-See-Me 184/55 (p=2e-17),
  MathVision 113/78 (p=0.01). VCD: no clear difference.
- **On Do-You-See-Me counting questions it lists shapes the question didn't ask about**:
  2.2 non-target shape types per answer vs 1.0; more than baseline on 57 questions, fewer on 5 (p=3e-12).
- **Its responses are longer**: median tokens 272→325 (VisualPuzzles), 166→210 (Do-You-See-Me),
  364→394 (MathVision).
- **With facts it names fewer visual things than baseline** (MathVision 34/69, p=0.0007), because baseline
  copies the facts in and PAI does not.

What it looks like in raw responses (facts run):
- MathVision 427. Facts: one bottom layer, two cubes on top. PAI: "By visually inspecting the modified
  block... Bottom layer: 6, Middle layer: 3, Top layer: 1", a layer that doesn't exist. Baseline walks
  through the facts line by line and gets 7 (correct).
- VisualPuzzles 740. Facts: panel 2 is two quadrilaterals, panel 4 two triangles. PAI writes panel 2 as
  "quadrilateral overlapping a triangle" and panel 4 as "triangle overlapping a quadrilateral",
  copying a template from the other panels.
- Baseline responses typically start "Relevant facts: ..." and paste the list; PAI responses start
  describing the image afresh.

### 3. It breaks attribute-filtered counting through mix-ups (judge-free category result)

| Do-You-See-Me category | Baseline correct | PAI fixed / broken | VCD fixed / broken |
|---|---|---|---|
| Count shapes of a given colour (47) | 39 | **1 / 10** | 0 / 5 |
| Count concentric shapes (28) | 11 | **2 / 11** | 3 / 8 |

- When PAI breaks a Do-You-See-Me counting question, it **overcounts**: 32 over vs 11 under (p=0.002).
  VCD: 18 vs 15. On colour/shape questions PAI makes nine +1 overcounts vs baseline's three.
- Raw responses: baseline does a targeted search ("identify the triangles, then check which are blue").
  PAI inventories the whole scene, then mixes attributes: "a red cross... we consider it a triangle for
  the count" (doyouseeme_1116); "Cross (black and black)" (1220); for "count the octagons" it adds up
  every shape, 10 stars + 4 circles + 6 octagons + 1 = 21 (1519).
- Listing more shapes does not by itself lower accuracy (PAI is right 23/48 with a wide inventory,
  28/55 with a narrow one). The errors come from attribute binding inside the longer list.

### 4. What it seems to fix (answer-level only; does not survive the soundness filter)

- VisualPuzzles "spatial" puzzles: 19 fixed / 6 broken (judge-free category, p<0.05).
- Flip judge: "where / how many" errors (position, counting) 48 fixed / 26 broken (p=0.014);
  "what it looks like" errors (shape, measurement, colour, correspondence) 28 / 50 (p=0.017).
  Not consistent across benchmarks (Do-You-See-Me is reversed), and with only sound answers it
  becomes 6/8 and 5/8.
- Several of PAI's few sound fixes are completeness fixes: all 4 ducks, all 10 triangles,
  8 visible squares, a second small square (visualpuzzles_1229, 197, 391; doyouseeme_1849).
- Missed vs invented (flip judge wording): PAI fixes more baseline *misses* (22 vs 14 inventions) and
  breaks more by *inventing* (23 vs 13 misses); p=0.06, borderline.

### 5. Side effect: foreign-script intrusions

10 of 900 PAI responses switch into Chinese/Japanese/Korean mid-answer ("看了一眼狗", doyouseeme_1098
switches entirely), vs 1 for baseline and 1 for VCD (p=0.012).

### PAI: interpretation

PAI adds 20% to positive image attention scores at the last position, at every generated token, from
layer 2 on, and contrasts against the same prompt without the image (γ=1.1).

1. **More image attention at every step → the model keeps describing the image.** This fits longer
   responses, more visual terms, and scene inventories instead of targeted search.
2. **Image beats text when both describe the same thing.** The supplied facts compete with the image;
   the question does not. PAI keeps the question but replaces the facts with its own reading, which is
   exactly the "trust the image over language" goal, applied where the text was correct.
3. **More items in play plus per-step image boosting → attribute mix-ups.** Shapes and colours of
   neighbouring objects get combined, producing +1 overcounts on filtered counts. The same breadth
   helps when the answer needs every item.
4. **Foreign-script tokens** most likely come from the no-image guidance amplifying unusual tokens
   (the attention boost alone shouldn't change the language). Untested.

None of these steps is measured inside the model; E1 (attention-only vs guidance-only) and E2 (attention
logging) in `report_next_steps.md` test them. E1 can be run on Do-You-See-Me colour/shape and
concentric counting (75 questions) as well as the facts set: the scene-inventory measure and the
overcount direction are automatic.

## VCD

### 1. It changes many answers, without a direction

- Answers change on 185, 141 and 168 of 300 questions (VisualPuzzles, Do-You-See-Me, MathVision);
  PAI 170, 183, 211. VCD's response starts differing from baseline's later (median 18–27 words vs
  PAI's 4–7).
- No systematic shift in anything we tested: answer distribution, response length, writing style,
  fact use (55% vs 57%, p=0.25), visual terms, question restatement, target colour, grid position or
  direction, features of misperceived items, or missed vs invented details (p=1.0).

### 2. It mostly flips fragile answers

Break rate of baseline's correct answers, by whether baseline's reasoning was sound (Decision labels):

| Method | Sound baseline answers broken | Lucky baseline answers broken | Fisher p |
|---|---|---|---|
| PAI | 26 / 88 (30%) | 98 / 191 (51%) | 0.0007 |
| VCD | 18 / 88 (20%) | 89 / 191 (47%) | 3e-5 |

All methods break lucky answers about twice as often as sound ones; VCD breaks sound answers least.
This is why VCD's count of sound answers holds while PAI's falls.

### 3. Weak or inconclusive leads

- **Missed elements:** 3 fixed / 11 broken (p=0.06), but only 1 of the 11 is a sound pair.
  Missed items are often small, inner or partly hidden (a small black cone behind a sphere,
  doyouseeme_2359; a small orange pentagon, 1185; inner concentric triangles, 1460). VCD's design
  should *boost* detail visible only in the clean image, so this would be the opposite of intent.
  Too few sound cases to claim.
- **MathVision gain (+11 net):** about 5 of its 37 fixes are sound; the rest reach the right letter with
  flawed reasoning.

### VCD: interpretation

VCD subtracts the prediction from a diffusion-noised image (α=1) and keeps only tokens near the top of
the clean prediction (plausibility cutoff). In practice this re-ranks near-tied tokens. Near-ties are
where the model is unsure, so changes land on uncertain questions and mostly spare answers the model
reasons soundly. That reads as an **undirected perturbation of the decoding path**, not a targeted
change in perception. We cannot see the intended "suppress prior-driven content" effect in written
answers; it may need token-level measures (for example, which tokens VCD down-weights).

### 4. Predictions from VCD's mechanism, tested

Mechanism (`mmdiag/interventions/vcd.py`): patch-wise diffusion noise at step 500 (signal kept ×0.86,
noise std 0.5 on normalised pixels); next-token scores become 2·clean − 1·noised, restricted to tokens
within 10× of the top clean probability (β=0.1). So VCD boosts what the clean image supports more than
the noised one, leaves equally supported tokens alone, and penalises what the noised image supports more.
Scripts: `vcd_predictions.py`, `vcd_yesbias.py`, `vcd_detail.py`, `vcd_photo.py`, `fragility.py`, `divergence.py`.

| # | Prediction | Result |
|---|---|---|
| 1 | Fewer hedges ("appears", "seems", "unclear"): a grainy image pushes toward hedging, which gets penalised | **Confirmed on natural photos:** GQA 0.97 → 0.72 hedges per 100 words (fewer in 250, more in 149, p=5e-7). Diagram benchmarks hedge rarely (0.1–0.2 per 100 words), no change. PAI: no decrease |
| 2 | Fewer repetition loops (a language habit, loses ground relatively) | **Not confirmed:** repeated 4-grams unchanged on all benchmarks; cut-offs only 40 → 30 |
| 3 | Fewer default "yes" answers (the original paper's POPE result on LLaVA) | **Doesn't apply:** Qwen has no yes-bias. GQA yes/no: baseline says yes 97 times vs 101 gold-yes; existence questions 49 vs 48. VCD switches 8 toward yes, 7 toward no |
| 4 | Better at fine detail (digits, labels, small or thin parts), which noise destroys | **Not confirmed:** of 222 baseline perception failures, VCD fixes 20% with digits in the facts vs 14% without (p=0.41); PAI shows the same tilt. Missed small/inner elements even lean the other way (section 3) |
| 5 | No help on coarse attributes (colour, large shapes), which survive noise | Consistent (colour/shape counting 0 fixed / 5 broken), but a missing effect is weak evidence |
| 6 | Acts only where the top tokens are near-tied, so changes start later and hit uncertain answers | **Confirmed:** first difference at median 18–27 words vs PAI's 4–7; breaks 20% of sound vs 47% of lucky baseline answers (p=3e-5) |
| 7 | Acts more on natural photos (noise wipes out texture) than on clean diagrams | **Confirmed for divergence:** on VisualPuzzles, analogical (photo) puzzles diverge at median 9.5 words vs 20 for diagram puzzles (permutation p=0.002); answer changes 70% vs 60% (p=0.17). PAI: 4 vs 5 words (p=0.31) |

### VCD: interpretation (updated)

VCD only bites where the noise actually changes the evidence. Our benchmarks are mostly clean synthetic
diagrams (high-contrast lines and shapes) that likely survive step-500 noise well. Then clean and noised
predictions mostly agree, 2·clean − noised ≈ clean, and VCD reduces to reshuffling near-tied tokens: frequent
answer changes on uncertain questions, no consistent direction, sound answers mostly spared. On natural
photos the noise removes more, so VCD acts earlier and reduces hedging. And the failure it was built for
(yes-bias and object hallucination in LLaVA-1.5) is not present in Qwen2.5-VL, so there is little for it to fix.

Cheap follow-ups that would test this directly:
- **Noise sweep on diagrams** (noise step 500 → 750 → 900, `--set vcd.noise_step=...` with new tags) on
  Do-You-See-Me plus VisualPuzzles: if the explanation is right, divergence moves earlier and fine-detail
  effects appear only at higher noise.
- **Clean-vs-noised disagreement per question** (KL between the two next-token distributions at the answer
  step, one forward pass each): should predict which questions VCD changes, and be larger on photos.

## What did not hold up

- **Answer-letter prior shift.** PAI's multiple-choice answers drift toward later letters (MathVision D:
  22→43), but paired tests are not significant (p=0.14–0.23 per benchmark).
- **PAI loses the question in general.** The word 3-gram drop is a style effect; key terms are kept.
- **PAI sticks to its no-facts answer** when facts are added: 27% vs 24% for baseline, p=0.29.
- **Spatial position effects** on Do-You-See-Me grid counting: no pattern by grid size, direction,
  cells to the edge, or number of grids (all methods 15–19 of 93 correct).
- **Colour of the target object:** no pattern for either method.
- **Keyword features of misperceived items** (hidden, small, edge, line, text, colour): fixed and broken
  look the same for both methods.

## Caveats

- Everything is from written responses. "Describes the scene itself" and "mixes attributes" are
  behaviours, not internal mechanisms.
- Category results are judge-free; subtype and soundness results rely on Claude/Decision judgments
  without human checks.
- Many tests were run; treat p-values near 0.05 as leads. The strong PAI results (p<1e-5) are far
  beyond any reasonable correction.
- Settings are untuned LLaVA defaults on Qwen; results describe these settings.
