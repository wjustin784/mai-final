"""Generate the controlled scenes for the image-vs-text test (docs/probe_experiment.md). CPU, a few seconds.

  python make_scenes.py            # writes data/scenes/scenes.json and data/scenes/images/*.png

The output is committed, so there is no need to run this on the GPU machine. Each scene is a white 672 x 672 image
(exactly 24 x 24 visual tokens, no resizing) with non-overlapping coloured shapes and one question,
"How many blue triangles are in the image?". Each scene also has two descriptions that differ in ONE number: the
target's count is right in one and off by 2 in the other.
"""
import json
import math
import os
import random

from PIL import Image, ImageDraw

from mmdiag.config import ROOT, stable_seed

OUT = os.path.join(ROOT, 'data', 'scenes')
SIZE, CELLS = 672, 7
COLORS = {'red': (220, 40, 40), 'blue': (40, 80, 220), 'green': (30, 150, 60), 'yellow': (245, 205, 30),
          'purple': (140, 50, 170), 'black': (25, 25, 25)}
SHAPES = ['triangle', 'circle', 'square', 'star', 'diamond']
CLUTTER = {'low': (6, 4), 'medium': (16, 7), 'high': (28, 10)}   # (distractor objects, distractor types)
PER_LEVEL = 60
COUNTS = [3, 4, 5, 6, 7, 8]


def phrase(n, color, shape):
    return f'{n} {color} {shape}' + ('' if n == 1 else 's')


def make_scene(index, clutter, count, offset, seed=42):
    rng = random.Random(stable_seed(seed, 'scene', index))
    n_other, n_types = CLUTTER[clutter]
    color, shape = rng.choice(list(COLORS)), rng.choice(SHAPES)
    # Half of the distractor types share the target's colour or shape (alternating), the rest share neither.
    same_color = [(color, s) for s in SHAPES if s != shape]
    same_shape = [(c, shape) for c in COLORS if c != color]
    neither = [(c, s) for c in COLORS for s in SHAPES if c != color and s != shape]
    for pool in (same_color, same_shape, neither):
        rng.shuffle(pool)
    near = [t for pair in zip(same_color, same_shape) for t in pair][:math.ceil(n_types / 2)]
    types = near + neither[:n_types - len(near)]
    counts = dict.fromkeys(types, 1)
    for _ in range(n_other - n_types):
        counts[rng.choice(types)] += 1
    objects = [(color, shape)] * count + [t for t, n in counts.items() for _ in range(n)]

    cell, placed = SIZE // CELLS, []
    for (c, s), k in zip(objects, rng.sample(range(CELLS ** 2), len(objects))):
        r = rng.randint(24, 32)
        jitter = cell // 2 - r - 3
        x = (k % CELLS) * cell + cell // 2 + rng.randint(-jitter, jitter)
        y = (k // CELLS) * cell + cell // 2 + rng.randint(-jitter, jitter)
        placed.append({'color': c, 'shape': s, 'target': (c, s) == (color, shape),
                       'box': [x - r, y - r, x + r, y + r]})
    rng.shuffle(placed)
    lines = [((color, shape), count)] + list(counts.items())
    rng.shuffle(lines)
    describe = lambda n: [phrase(n if t == (color, shape) else m, *t) for t, m in lines]
    return {'id': f'scenes_{index:03d}', 'image': f'images/{index:03d}.png', 'clutter': clutter,
            'question': f'How many {color} {shape}s are in the image?',
            'answer': count, 'wrong_count': count + offset,
            'target_line': [t for t, _ in lines].index((color, shape)),
            'description_correct': describe(count), 'description_wrong': describe(count + offset),
            'n_same_color': sum(n for (c, _), n in counts.items() if c == color),
            'n_same_shape': sum(n for (_, s), n in counts.items() if s == shape),
            'objects': placed}


def draw(scene):
    up = 4   # supersampling for smooth edges
    im = Image.new('RGB', (SIZE * up, SIZE * up), 'white')
    d = ImageDraw.Draw(im)
    for o in scene['objects']:
        x0, y0, x1, y1 = (v * up for v in o['box'])
        cx, cy, r, fill = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, COLORS[o['color']]
        polar = lambda k, n, rad: (cx + rad * math.sin(2 * math.pi * k / n), cy - rad * math.cos(2 * math.pi * k / n))
        if o['shape'] == 'circle':
            d.ellipse((x0, y0, x1, y1), fill=fill)
        elif o['shape'] == 'square':
            d.rectangle((cx - .82 * r, cy - .82 * r, cx + .82 * r, cy + .82 * r), fill=fill)
        elif o['shape'] == 'triangle':
            d.polygon([(cx, y0), (x1, y1 - .1 * r), (x0, y1 - .1 * r)], fill=fill)
        elif o['shape'] == 'diamond':
            d.polygon([(cx, y0), (cx + .72 * r, cy), (cx, y1), (cx - .72 * r, cy)], fill=fill)
        else:
            d.polygon([polar(k, 10, r if k % 2 == 0 else .42 * r) for k in range(10)], fill=fill)
    return im.resize((SIZE, SIZE), Image.LANCZOS)


def build():
    # Counts and the direction of the wrong number are balanced within each clutter level.
    plan = [(level, COUNTS[k % len(COUNTS)], 2 if (k // len(COUNTS)) % 2 else -2)
            for level in CLUTTER for k in range(PER_LEVEL)]
    return [make_scene(i, *p) for i, p in enumerate(plan)]


if __name__ == '__main__':
    os.makedirs(os.path.join(OUT, 'images'), exist_ok=True)
    scenes = build()
    for s in scenes:
        draw(s).quantize(64).save(os.path.join(OUT, s['image']), optimize=True)
    with open(os.path.join(OUT, 'scenes.json'), 'w') as f:
        json.dump(scenes, f, indent=1)
    print(f'{len(scenes)} scenes -> {OUT}')
