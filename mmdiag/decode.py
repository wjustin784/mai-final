"""Greedy batched decoding shared by ALL methods, with an optional second (contrast) branch.

We do not use HF generate() + a LogitsProcessor: Qwen2.5-VL stores `rope_deltas` on the model
object, so a second branch with a different prompt would silently corrupt the first one's positions.
Here each branch owns its KV cache, attention mask and M-RoPE offset.
"""
import torch
from transformers import DynamicCache


class Branch:
    def __init__(self, model, inputs):
        self.model = model
        self.inputs = inputs
        self.mask = inputs['attention_mask']
        self.cache = DynamicCache()
        self.delta = None

    def _forward(self, embeds, position_ids):
        out = self.model.model(inputs_embeds=embeds, position_ids=position_ids,
                               attention_mask=self.mask, past_key_values=self.cache, use_cache=True)
        # Only the last position goes through lm_head (full-sequence logits would take GBs).
        return self.model.lm_head(out.last_hidden_state[:, -1]).float()

    def prefill(self):
        ids, grid = self.inputs['input_ids'], self.inputs.get('image_grid_thw')
        embeds = self.model.model.embed_tokens(ids)
        if grid is not None:
            feats = self.model.visual(self.inputs['pixel_values'].type(self.model.visual.dtype),
                                      grid_thw=grid)
            image_mask = (ids == self.model.config.image_token_id).unsqueeze(-1).expand_as(embeds)
            embeds = embeds.masked_scatter(image_mask, feats.to(embeds.dtype))
        pos, self.delta = self.model.get_rope_index(ids, grid, attention_mask=self.mask)
        return self._forward(embeds, pos)

    def step(self, tokens):
        pos = (self.mask.shape[1] + self.delta).view(1, -1, 1).expand(3, -1, 1)
        self.mask = torch.cat([self.mask, self.mask.new_ones(len(tokens), 1)], dim=1)
        return self._forward(self.model.model.embed_tokens(tokens[:, None]), pos)


@torch.inference_mode()
def generate(vlm, inputs, intervention, questions, item_ids, max_new_tokens):
    """Returns a list of dicts(text, n_tokens, truncated)."""
    main = Branch(vlm.model, inputs)
    contrast_inputs = intervention.contrast_inputs(inputs, questions, item_ids)
    contrast = Branch(vlm.model, contrast_inputs) if contrast_inputs is not None else None
    intervention.begin(inputs)

    n = len(questions)
    eos = torch.tensor(vlm.eos_ids, device=vlm.device)
    done = torch.zeros(n, dtype=torch.bool, device=vlm.device)
    tokens, steps = None, []
    for _ in range(max_new_tokens):
        with intervention.main_branch():
            logits = main.prefill() if tokens is None else main.step(tokens)
        if contrast is not None:
            other = contrast.prefill() if tokens is None else contrast.step(tokens)
            logits = intervention.combine(logits, other)
        tokens = intervention.choose(logits).argmax(-1).masked_fill(done, vlm.pad_id)
        steps.append(tokens)
        done |= torch.isin(tokens, eos)
        if done.all():
            break

    results = []
    for row, finished in zip(torch.stack(steps, 1).tolist(), done.tolist()):
        if finished:
            row = row[:next(i for i, t in enumerate(row) if t in vlm.eos_ids)]
        results.append({'text': vlm.processor.tokenizer.decode(row, skip_special_tokens=True),
                        'n_tokens': len(row), 'truncated': not finished})
    return results
