"""Config loading and small shared helpers."""
import hashlib
import os
import random

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(path=None, overrides=()):
    """Load YAML; `overrides` are dotted assignments such as 'pai.alpha=0.5'."""
    with open(path or os.path.join(ROOT, 'configs', 'default.yaml')) as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        key, sep, value = item.partition('=')
        *parents, leaf = key.split('.')
        node = cfg
        for p in parents:
            node = node[p]
        if not sep or leaf not in node:
            raise KeyError(f'bad config override: {item!r}')
        node[leaf] = yaml.safe_load(value)
    return cfg


def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def stable_seed(*parts):
    """Process-independent integer seed (unlike hash())."""
    return int(hashlib.sha256('|'.join(map(str, parts)).encode()).hexdigest()[:12], 16)
