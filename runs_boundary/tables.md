## 1. Noise floor: do the methods flip answers differently from a harmless change?

### All three benchmarks (900 questions, baseline right on 31%)

| run | right | answer changed | fixed | broken | net | wrong answer moved: now right | cut off |
|---|---|---|---|---|---|---|---|
| pai | 30% | 63% | 118 | 124 | -6 | 105/369 (28%) | 28 |
| vcd | 32% | 55% | 117 | 107 | +10 | 105/334 (31%) | 30 |
| reworded | 32% | 45% | 88 | 80 | +8 | 80/273 (29%) | 34 |
| sample1 | 32% | 60% | 128 | 117 | +11 | 117/373 (31%) | 5 |
| sample2 | 35% | 59% | 141 | 109 | +32 | 125/374 (33%) | 7 |

Method against each control on the same questions (method right only / control right only):

| method | reworded | sample1 | sample2 |
|---|---|---|---|
| pai | +126 / -140 (p=0.43) | +133 / -150 (p=0.34) | +120 / -158 (p=0.026) |
| vcd | +106 / -104 (p=0.95) | +121 / -122 (p=1) | +123 / -145 (p=0.2) |

### visualpuzzles (300 questions, baseline right on 30%)

| run | right | answer changed | fixed | broken | net | wrong answer moved: now right | cut off |
|---|---|---|---|---|---|---|---|
| pai | 35% | 57% | 53 | 39 | +14 | 49/112 (44%) | 11 |
| vcd | 33% | 62% | 55 | 47 | +8 | 51/123 (41%) | 6 |
| reworded | 30% | 46% | 35 | 34 | +1 | 34/93 (37%) | 7 |
| sample1 | 27% | 62% | 45 | 55 | -10 | 41/119 (34%) | 2 |
| sample2 | 35% | 61% | 61 | 47 | +14 | 56/123 (46%) | 3 |

Method against each control on the same questions (method right only / control right only):

| method | reworded | sample1 | sample2 |
|---|---|---|---|
| pai | +55 / -42 (p=0.22) | +65 / -41 (p=0.025) | +57 / -57 (p=1) |
| vcd | +45 / -38 (p=0.51) | +50 / -32 (p=0.06) | +53 / -59 (p=0.64) |

### doyouseeme (300 questions, baseline right on 40%)

| run | right | answer changed | fixed | broken | net | wrong answer moved: now right | cut off |
|---|---|---|---|---|---|---|---|
| pai | 34% | 61% | 30 | 48 | -18 | 25/110 (23%) | 10 |
| vcd | 37% | 47% | 25 | 34 | -9 | 22/90 (24%) | 13 |
| reworded | 36% | 39% | 17 | 28 | -11 | 15/74 (20%) | 7 |
| sample1 | 40% | 54% | 34 | 32 | +2 | 32/113 (28%) | 1 |
| sample2 | 39% | 55% | 34 | 37 | -3 | 32/113 (28%) | 0 |

Method against each control on the same questions (method right only / control right only):

| method | reworded | sample1 | sample2 |
|---|---|---|---|
| pai | +37 / -44 (p=0.51) | +33 / -53 (p=0.04) | +31 / -46 (p=0.11) |
| vcd | +34 / -32 (p=0.9) | +34 / -45 (p=0.26) | +38 / -44 (p=0.58) |

### mathvision (300 questions, baseline right on 23%)

| run | right | answer changed | fixed | broken | net | wrong answer moved: now right | cut off |
|---|---|---|---|---|---|---|---|
| pai | 23% | 70% | 35 | 37 | -2 | 31/147 (21%) | 7 |
| vcd | 27% | 56% | 37 | 26 | +11 | 32/121 (26%) | 11 |
| reworded | 29% | 50% | 36 | 18 | +18 | 31/106 (29%) | 20 |
| sample1 | 30% | 64% | 49 | 30 | +19 | 44/141 (31%) | 2 |
| sample2 | 30% | 61% | 46 | 25 | +21 | 37/138 (27%) | 4 |

Method against each control on the same questions (method right only / control right only):

| method | reworded | sample1 | sample2 |
|---|---|---|---|
| pai | +34 / -54 (p=0.042) | +35 / -56 (p=0.035) | +32 / -55 (p=0.018) |
| vcd | +27 / -34 (p=0.44) | +37 / -45 (p=0.44) | +32 / -42 (p=0.3) |

## 2. Where do the flips fall? Questions grouped by how many controls changed the answer

| controls that changed it | n | pai: fixed/wrong, broken/right | vcd: fixed/wrong, broken/right |
|---|---|---|---|
| 0 | 174 | 12/72, 25/102 | 10/72, 9/102 |
| 1 | 210 | 26/131, 37/79 | 23/131, 33/79 |
| 2 | 285 | 38/218, 40/67 | 41/218, 44/67 |
| 3 | 231 | 42/200, 22/31 | 43/200, 21/31 |

### Real effects: flips on stable questions, by category

| category | stable questions | pai fixed / broken | vcd fixed / broken |
|---|---|---|---|
| doyouseeme: 3D_shape_discrimination | 11 | 1 / 1 | 1 / 0 |
| doyouseeme: 3D_visual_form_constancy | 7 | 1 / 0 | 0 / 0 |
| doyouseeme: color_and_shape_disambiguation | 28 | 0 / 6 (p=0.031) | 0 / 2 |
| doyouseeme: geometric_dataset | 4 | 0 / 3 | 1 / 1 |
| doyouseeme: visual_closure | 5 | 1 / 0 | 0 / 1 |
| doyouseeme: visual_form_constancy | 7 | 1 / 2 | 0 / 0 |
| doyouseeme: visual_spatial | 7 | 2 / 0 | 0 / 0 |
| mathvision: algebra | 3 | 0 / 1 | 0 / 0 |
| mathvision: analytic geometry | 3 | 0 / 1 | 1 / 0 |
| mathvision: arithmetic | 5 | 0 / 1 | 0 / 0 |
| mathvision: combinatorial geometry | 5 | 1 / 1 | 1 / 1 |
| mathvision: counting | 2 | 0 / 0 | 1 / 0 |
| mathvision: logic | 1 | 1 / 0 | 0 / 0 |
| mathvision: metric geometry - angle | 4 | 0 / 1 | 0 / 0 |
| mathvision: metric geometry - area | 6 | 1 / 2 | 0 / 2 |
| mathvision: solid geometry | 2 | 0 / 1 | 0 / 0 |
| mathvision: topology | 3 | 0 / 1 | 0 / 0 |
| mathvision: transformation geometry | 1 | 1 / 0 | 1 / 0 |
| visualpuzzles: algorithmic | 18 | 0 / 2 | 1 / 2 |
| visualpuzzles: analogical | 5 | 0 / 0 | 1 / 0 |
| visualpuzzles: deductive | 11 | 1 / 2 | 1 / 0 |
| visualpuzzles: spatial | 5 | 1 / 0 | 1 / 0 |

## 3. The boundary: which wrong answers can be fixed? (872 questions with signals)

Check: the model reproduces 99% of the saved baseline tokens (should be close to 100%).

### Baseline wrong: share fixed

| group | n | pai | vcd | reworded | sample1 | sample2 | pai right minus controls (95% interval) | vcd right minus controls (95% interval) |
|---|---|---|---|---|---|---|---|---|
| leans right, image pushes to right | 108 | 38% | 26% | 21% | 32% | 34% | +9% (-2% to +19%) | -3% (-13% to +6%) |
| leans right, image does not push | 31 | 45% | 26% | 16% | 32% | 23% | +22% (+5% to +38%) | +2% (-11% to +15%) |
| leans wrong, image pushes to right | 148 | 18% | 18% | 9% | 20% | 20% | +1% (-6% to +8%) | +1% (-5% to +8%) |
| leans wrong, image does not push | 308 | 12% | 18% | 15% | 17% | 22% | -6% (-10% to -2%) | -0% (-5% to +4%) |

### Baseline right: share broken

| group | n | pai | vcd | reworded | sample1 | sample2 | pai right minus controls (95% interval) | vcd right minus controls (95% interval) |
|---|---|---|---|---|---|---|---|---|
| leans right, image pushes to right | 147 | 29% | 29% | 18% | 29% | 24% | -5% (-12% to +2%) | -6% (-12% to +0%) |
| leans right, image does not push | 11 | 55% | 27% | 36% | 45% | 45% | -12% (-48% to +30%) | +15% (-15% to +45%) |
| leans wrong, image pushes to right | 44 | 57% | 52% | 39% | 50% | 50% | -11% (-27% to +7%) | -6% (-20% to +8%) |
| leans wrong, image does not push | 75 | 67% | 51% | 43% | 64% | 61% | -11% (-22% to +1%) | +5% (-6% to +17%) |

### Which signal predicts a fix? AUC among baseline's wrong answers (0.5 = no information)

| signal | pai | vcd | reworded | sample1 | sample2 |
|---|---|---|---|---|---|
| lean at once (uses the answer) | 0.68 | 0.58 | 0.58 | 0.57 | 0.60 |
| image push (uses the answer) | 0.60 | 0.53 | 0.51 | 0.56 | 0.53 |
| VCD's own margin (uses the answer) | 0.67 | 0.59 | 0.56 | 0.57 | 0.58 |
| PAI's own margin (uses the answer) | 0.64 | 0.60 | 0.56 | 0.56 | 0.58 |
| near-ties in the response | 0.47 | 0.48 | 0.44 | 0.48 | 0.47 |
| tokens VCD would change | 0.47 | 0.58 | 0.56 | 0.50 | 0.55 |
| tokens guidance would change | 0.47 | 0.53 | 0.55 | 0.50 | 0.55 |

### Does the image still matter when the answer is written?

| benchmark | n | hiding the image flips the answer: at once | after reasoning | image effect per token (KL): 1st quarter | 2nd | 3rd | 4th | leans right at once | right after reasoning |
|---|---|---|---|---|---|---|---|---|---|
| visualpuzzles | 288 | 33% | 4% | 0.54 | 0.24 | 0.16 | 0.10 | 33% | 31% |
| doyouseeme | 261 | 52% | 0% | 0.51 | 0.28 | 0.16 | 0.07 | 46% | 46% |
| mathvision | 272 | 17% | 1% | 0.22 | 0.12 | 0.05 | 0.04 | 27% | 24% |

