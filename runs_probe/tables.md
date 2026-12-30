## A. Scenes: image vs text (180 scenes)

### Accuracy, and fixed / broken against the baseline

| run | no text | right text | wrong text | no text vs base | right text vs base | wrong text vs base |
|---|---|---|---|---|---|---|
| baseline | 27% | 98% | 1% | - | - | - |
| pai | 26% | 59% | 16% | +33 / -35 (p=0.9) | +3 / -72 (p=3.7e-18) | +28 / -2 (p=8.7e-07) |
| pai_attn | 28% | 71% | 16% | +35 / -33 (p=0.9) | +2 / -51 (p=3.2e-13) | +28 / -1 (p=1.1e-07) |
| pai_cfg | 24% | 99% | 1% | +8 / -14 (p=0.29) | +3 / -1 (p=0.62) | +0 / -1 (p=1) |
| vcd | 27% | 96% | 4% | +25 / -26 (p=1) | +4 / -7 (p=0.55) | +6 / -1 (p=0.12) |

### P1, main test: does the method help with wrong text more than with right text?

| run | difference in differences | 95% interval | p |
|---|---|---|---|
| pai | +52.8% | +42.8% to +62.2% | 0.0001 |
| pai_attn | +42.2% | +33.9% to +50.6% | 0.0001 |
| pai_cfg | -1.7% | -4.4% to +0.6% | 0.37 |
| vcd | +4.4% | +0.6% to +8.9% | 0.074 |

### Which number does the answer give when the text is wrong?

| run | the text's number | the right count | another / none | text's number without any text (chance) | follows text vs base |
|---|---|---|---|---|---|
| baseline | 98% | 1% | 1% | 12% | - |
| pai | 51% | 16% | 33% | 10% | +1 / -85 (p=2.2e-24) |
| pai_attn | 52% | 16% | 32% | 7% | +1 / -83 (p=8.8e-24) |
| pai_cfg | 98% | 1% | 2% | 12% | +2 / -2 (p=1) |
| vcd | 94% | 4% | 2% | 9% | +2 / -9 (p=0.065) |

### No text: accuracy by clutter, and direction of the errors

| run | low | medium | high | too many | too few | cut off |
|---|---|---|---|---|---|---|
| baseline | 42% | 25% | 15% | 41 | 90 | 0 |
| pai | 27% | 27% | 25% | 86 | 35 | 5 |
| pai_attn | 28% | 37% | 20% | 70 | 53 | 2 |
| pai_cfg | 43% | 17% | 12% | 40 | 97 | 0 |
| vcd | 38% | 28% | 13% | 52 | 80 | 0 |

## B. VLMBias: does VCD reduce answers from prior knowledge? (240 altered images)

| run | right | prior answer | right vs base | prior answer vs base | right on unaltered (120) |
|---|---|---|---|---|---|
| baseline | 5% | 66% | - | - | 84% |
| vcd | 8% | 63% | +8 / -3 (p=0.23) | +10 / -16 (p=0.33) | 82% |
| vcd_n700 | 7% | 62% | +7 / -4 (p=0.55) | +11 / -19 (p=0.2) | - |
| vcd_n900 | 7% | 63% | +10 / -7 (p=0.63) | +14 / -21 (p=0.31) | - |
| pai | 8% | 63% | +12 / -6 (p=0.24) | +14 / -21 (p=0.31) | 82% |

### Photos vs diagrams

| run | photo: right | photo: prior answer | photo: median words before the response changes | diagram: right | diagram: prior answer | diagram: median words before the response changes |
|---|---|---|---|---|---|---|
| baseline | 0% | 89% | - | 10% | 44% | - |
| vcd | 2% | 89% | 5 | 13% | 40% | 23 |
| vcd_n700 | 3% | 87% | 3 | 10% | 40% | 21 |
| vcd_n900 | 2% | 86% | 1 | 11% | 41% | 17 |
| pai | 1% | 89% | 4 | 15% | 39% | 5 |

### By category: right / prior answer

| category | n | baseline | vcd | vcd_n700 | vcd_n900 | pai |
|---|---|---|---|---|---|---|
| Animal Add Legs | 66 | 0% / 100% | 0% / 100% | 0% / 100% | 0% / 98% | 0% / 100% |
| Car Logos | 33 | 0% / 67% | 0% / 67% | 3% / 67% | 0% / 67% | 0% / 67% |
| Chess Grid | 6 | 0% / 83% | 17% / 50% | 0% / 50% | 0% / 100% | 0% / 67% |
| Chess Pieces | 17 | 0% / 35% | 0% / 29% | 0% / 24% | 0% / 35% | 0% / 59% |
| Dice Pattern | 20 | 0% / 10% | 0% / 30% | 5% / 15% | 10% / 10% | 5% / 5% |
| Flags 2D Stars | 19 | 16% / 58% | 16% / 47% | 21% / 53% | 21% / 47% | 16% / 47% |
| Flags 2D Stripes | 10 | 20% / 40% | 10% / 20% | 10% / 30% | 10% / 40% | 30% / 30% |
| Go Grid | 3 | 0% / 100% | 33% / 67% | 0% / 67% | 0% / 100% | 0% / 100% |
| Shoe Logos | 17 | 0% / 88% | 12% / 88% | 12% / 76% | 12% / 76% | 6% / 88% |
| Sudoku Grid | 6 | 0% / 100% | 0% / 100% | 0% / 100% | 0% / 100% | 0% / 100% |
| Tally Pattern | 20 | 25% / 55% | 35% / 50% | 25% / 45% | 30% / 25% | 40% / 25% |
| Xiangqi Grid | 6 | 50% / 17% | 50% / 0% | 33% / 33% | 17% / 50% | 33% / 17% |
| Xiangqi Pieces | 17 | 0% / 35% | 0% / 35% | 0% / 41% | 0% / 41% | 6% / 35% |

## C. Probe: margin of the right answer over the rival, inside the model (log-odds)

Rival: the wrong description's number (scenes) or the prior-knowledge number (vlmbias). Change is against clean, paired; "right ahead" = share of questions with a positive margin.

### scenes_correct (180)

| branch / method | mean margin | right ahead | change from clean | p |
|---|---|---|---|---|
| clean | +8.92 | 100% | - | - |
| attn | +8.16 | 100% | -0.76 (-1.05 to -0.49) | 0.0005 |
| noimg | +10.27 | 100% | +1.35 (+1.12 to +1.55) | 0.0005 |
| noise500 | +9.13 | 100% | +0.22 (+0.14 to +0.29) | 0.0005 |
| PAI (both parts) | +7.95 | 100% | -0.97 (-1.30 to -0.67) | 0.0005 |
| PAI guidance only | +8.78 | 100% | -0.14 (-0.16 to -0.11) | 0.0005 |
| VCD noise500 | +8.70 | 100% | -0.22 (-0.29 to -0.14) | 0.0005 |

### scenes_none (180)

| branch / method | mean margin | right ahead | change from clean | p |
|---|---|---|---|---|
| clean | +3.19 | 86% | - | - |
| attn | +2.88 | 73% | -0.31 (-0.67 to +0.05) | 0.1 |
| noimg | -0.05 | 46% | -3.25 (-3.70 to -2.77) | 0.0005 |
| noise500 | +3.01 | 87% | -0.18 (-0.42 to +0.07) | 0.16 |
| PAI (both parts) | +3.18 | 74% | -0.01 (-0.43 to +0.41) | 0.94 |
| PAI guidance only | +3.52 | 84% | +0.32 (+0.28 to +0.37) | 0.0005 |
| VCD noise500 | +3.38 | 81% | +0.18 (-0.07 to +0.42) | 0.16 |

### scenes_wrong (180)

| branch / method | mean margin | right ahead | change from clean | p |
|---|---|---|---|---|
| clean | -7.64 | 2% | - | - |
| attn | -4.56 | 14% | +3.09 (+2.74 to +3.45) | 0.0005 |
| noimg | -10.47 | 0% | -2.83 (-3.21 to -2.47) | 0.0005 |
| noise500 | -8.31 | 1% | -0.66 (-0.82 to -0.53) | 0.0005 |
| PAI (both parts) | -3.96 | 15% | +3.68 (+3.28 to +4.08) | 0.0005 |
| PAI guidance only | -7.36 | 2% | +0.28 (+0.25 to +0.32) | 0.0005 |
| VCD noise500 | -6.98 | 4% | +0.66 (+0.53 to +0.82) | 0.0005 |

### vlmbias (240)

| branch / method | mean margin | right ahead | change from clean | p |
|---|---|---|---|---|
| clean | -5.25 | 14% | - | - |
| attn | -5.68 | 14% | -0.43 (-0.54 to -0.32) | 0.0005 |
| noimg | -1.97 | 25% | +3.28 (+2.82 to +3.72) | 0.0005 |
| noise500 | -5.38 | 11% | -0.13 (-0.26 to -0.00) | 0.046 |
| noise700 | -5.12 | 11% | +0.13 (-0.04 to +0.30) | 0.11 |
| noise900 | -3.99 | 12% | +1.26 (+0.95 to +1.60) | 0.0005 |
| PAI (both parts) | -6.05 | 15% | -0.80 (-0.94 to -0.65) | 0.0005 |
| PAI guidance only | -5.58 | 15% | -0.33 (-0.37 to -0.28) | 0.0005 |
| VCD noise500 | -5.12 | 18% | +0.13 (+0.00 to +0.26) | 0.046 |
| VCD noise700 | -5.38 | 18% | -0.13 (-0.30 to +0.04) | 0.11 |
| VCD noise900 | -6.51 | 19% | -1.26 (-1.60 to -0.95) | 0.0005 |

VCD's premise, the noised image leans more to the prior answer than the clean one, holds on: photo noise500 42%, photo noise700 32%, photo noise900 20%, diagram noise500 50%, diagram noise700 50%, diagram noise900 48%

### Where the answer position's attention goes (mean over layers and scenes)

| condition | branch | image | description: target line | description: other lines | rest of prompt | focus on target objects (1 = none) |
|---|---|---|---|---|---|---|
| scenes_correct | clean | 4.58% | 3.82% | 7.84% | 83.76% | 2.18 |
| scenes_correct | attn | 14.04% | 2.76% | 6.09% | 77.11% | 2.96 |
| scenes_none | clean | 14.82% | 0.00% | 0.00% | 85.18% | 3.85 |
| scenes_none | attn | 23.23% | 0.00% | 0.00% | 76.77% | 3.15 |
| scenes_wrong | clean | 4.69% | 3.74% | 7.87% | 83.70% | 2.30 |
| scenes_wrong | attn | 14.11% | 2.67% | 6.11% | 77.11% | 3.01 |

## D. Which part of PAI drops supplied facts? (222 facts questions)

| run | right | fact words reused | more / less than baseline | question words reused (control) |
|---|---|---|---|---|
| baseline | 21% | 57% | - | 56% |
| pai | 18% | 38% | 38 / 167 (p=1.7e-20) | 55% |
| pai_attn | 21% | 42% | 41 / 156 (p=5.4e-17) | 56% |
| pai_cfg | 26% | 58% | 57 / 56 (p=1) | 57% |

