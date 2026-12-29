"""PAI: Paying More Attention to Image (Liu et al., ECCV 2024). Ref: github.com/LALBJ/PAI

Two parts, each with its own switch:
  use_attn  pre-softmax scores from the last position to image tokens: s <- s + alpha * |s|
  use_cfg   classifier-free guidance against the same prompt without the image
"""
import math
import types
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    apply_multimodal_rotary_pos_emb, repeat_kv)

from .base import Intervention


def cfg_combine(logits, other, gamma, beta):
    cond, uncond = logits.log_softmax(-1), other.log_softmax(-1)
    cutoff = cond.max(-1, keepdim=True).values + math.log(beta)
    return (gamma * (cond - uncond) + uncond).masked_fill(cond < cutoff, float('-inf'))


def make_forward(state, original):
    """Qwen2_5_VLSdpaAttention.forward with PAI's change on the last query position."""

    def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
                output_attentions=False, use_cache=False, cache_position=None,
                position_embeddings=None):
        if not state['active']:
            return original(hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                            past_key_value=past_key_value, output_attentions=output_attentions,
                            use_cache=use_cache, cache_position=cache_position,
                            position_embeddings=position_embeddings)
        b, q_len, _ = hidden_states.shape
        q, k, v = (proj(hidden_states).view(b, q_len, -1, self.head_dim).transpose(1, 2)
                   for proj in (self.q_proj, self.k_proj, self.v_proj))
        cos, sin = position_embeddings
        q, k = apply_multimodal_rotary_pos_emb(q, k, cos, sin, self.rope_scaling['mrope_section'])
        if past_key_value is not None:
            k, v = past_key_value.update(k, v, self.layer_idx,
                                         {'sin': sin, 'cos': cos, 'cache_position': cache_position})
        k, v = repeat_kv(k, self.num_key_value_groups), repeat_kv(v, self.num_key_value_groups)
        mask = None if attention_mask is None else attention_mask[:, :, :, :k.shape[-2]]

        # Last position, computed explicitly with amplified image scores.
        s = torch.matmul(q[:, :, -1:].float(), k.float().transpose(2, 3)) / math.sqrt(self.head_dim)
        img = F.pad(state['image_mask'], (0, k.shape[-2] - state['image_mask'].shape[1]))
        s = torch.where(img[:, None, None], s + state['alpha'] * s.abs(), s)
        if mask is not None:
            s = s + mask[:, :, -1:]
        weights = s.softmax(-1)
        if state.get('record') is not None:   # attention logging, used by probe.py only
            state['record'](self.layer_idx, weights[:, :, 0])
        last = torch.matmul(weights.to(v.dtype), v)

        if q_len > 1:   # prefill: every earlier position is unmodified
            rest = F.scaled_dot_product_attention(
                q.contiguous(), k.contiguous(), v.contiguous(), attn_mask=mask, is_causal=mask is None)
            last = torch.cat([rest[:, :, :-1], last], dim=2)
        out = last.transpose(1, 2).reshape(b, q_len, self.hidden_size)
        return self.o_proj(out), None, past_key_value

    return forward


class PAI(Intervention):
    def __init__(self, vlm, params, seed):
        super().__init__(vlm, params, seed)
        self.state = {'active': False, 'alpha': params['alpha'], 'image_mask': None}
        self.patched = []
        if params['use_attn']:
            for layer in vlm.llm_layers[params['start_layer']:params['end_layer']]:
                attn = layer.self_attn
                attn.forward = types.MethodType(make_forward(self.state, attn.forward), attn)
                self.patched.append(attn)

    def begin(self, inputs):
        self.state['image_mask'] = inputs['input_ids'] == self.vlm.image_token_id

    @contextmanager
    def main_branch(self):
        self.state['active'] = True
        try:
            yield
        finally:
            self.state['active'] = False   # the image-free branch is never amplified

    def contrast_inputs(self, inputs, questions, item_ids):
        return self.vlm.encode(questions) if self.p['use_cfg'] else None

    def combine(self, logits, other):
        return cfg_combine(logits, other, self.p['gamma'], self.p['beta'])

    def remove(self):
        for attn in self.patched:
            del attn.forward   # drops the instance override; the class method is back
        self.patched = []
