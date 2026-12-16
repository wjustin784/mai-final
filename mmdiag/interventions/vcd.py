"""VCD: Visual Contrastive Decoding (Leng et al., CVPR 2024). Ref: github.com/DAMO-NLP-SG/VCD"""
import torch

from ..config import stable_seed
from .base import Intervention


def alpha_bar(step, num_steps=1000):
    betas = torch.sigmoid(torch.linspace(-6, 6, num_steps)) * (0.5e-2 - 1e-5) + 1e-5
    return torch.cumprod(1 - betas, dim=0)[step].item()


def diffuse(patches, step, seed, temporal=2, patch=14):
    """Forward-diffusion noise on Qwen's flattened patches, shape (N, 3 * temporal * patch * patch).

    Qwen duplicates a still image into `temporal` identical frames. The noise must be shared by the
    copies, otherwise it partly averages out and the image is less distorted than intended.
    """
    gen = torch.Generator().manual_seed(seed)
    noise = torch.randn(len(patches), 3, 1, patch, patch, generator=gen)
    noise = noise.expand(-1, -1, temporal, -1, -1).reshape(len(patches), -1).to(patches)
    a = alpha_bar(step)
    return a ** 0.5 * patches + (1 - a) ** 0.5 * noise


def contrast(logits, other, alpha, beta):
    cutoff = logits.max(-1, keepdim=True).values + torch.log(torch.tensor(beta))
    return ((1 + alpha) * logits - alpha * other).masked_fill(logits < cutoff, float('-inf'))


class VCD(Intervention):
    def contrast_inputs(self, inputs, questions, item_ids):
        chunks = inputs['pixel_values'].split(inputs['image_grid_thw'].prod(-1).tolist())
        noisy = [diffuse(c, self.p['noise_step'], stable_seed(self.seed, i))
                 for c, i in zip(chunks, item_ids)]
        return {**inputs, 'pixel_values': torch.cat(noisy)}

    def combine(self, logits, other):
        return contrast(logits, other, self.p['alpha'], self.p['beta'])
