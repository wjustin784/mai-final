"""Noise-floor control: the unmodified model, but each token is a random draw from its own distribution, limited to
the tokens that PAI and VCD may also choose from (probability >= beta x the top one). It knows nothing about the image."""
import math

import torch

from ..config import stable_seed
from .base import Intervention


def draw(logits, uniform, temperature, beta):
    """Gumbel trick: the argmax of the result is a sample from softmax(logits / temperature) over the kept tokens."""
    cutoff = logits.max(-1, keepdim=True).values + math.log(beta)
    noise = -torch.log(-torch.log(uniform.clamp(1e-20, 1 - 1e-7)))
    return (logits / temperature + noise).masked_fill(logits < cutoff, float('-inf'))


class Sample(Intervention):
    def contrast_inputs(self, inputs, questions, item_ids):
        # One generator per question, so a result does not depend on batching or on resuming.
        self.generators = [torch.Generator(self.vlm.device).manual_seed(stable_seed(self.seed, self.p['draw'], i))
                           for i in item_ids]
        return None

    def choose(self, logits):
        u = torch.stack([torch.rand(logits.shape[-1], generator=g, device=logits.device) for g in self.generators])
        return draw(logits, u, self.p['temperature'], self.p['beta'])
