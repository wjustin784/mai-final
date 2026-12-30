"""Qwen2.5-VL loading, prompt construction and batching."""
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from .data import LETTERS

INSTRUCTIONS = {
    'cot': 'Think step by step. First state the relevant facts you see in the image, then reason '
           'to the answer. End with a final line in exactly this format:\nAnswer: <{slot}>',
    # Same request in other words: a harmless change that shows how unstable the answers are.
    'cot_reworded': 'Reason step by step. Begin by listing the facts in the image that matter, then work out the '
                    'answer. Finish with one last line in exactly this format:\nAnswer: <{slot}>',
    'direct': 'Reply with only one line in exactly this format:\nAnswer: <{slot}>',
}


FACTS_HEADER = 'Verified facts about the image (these are correct; rely on them):'


def build_question(item, style, facts=None):
    """facts: optional list of checked visual facts, put before the question. Without them the prompt is
    exactly the one used for the main results."""
    parts = [item.question]
    if facts:
        parts.insert(0, FACTS_HEADER + '\n' + '\n'.join(f'- {f}' for f in facts))
    if item.options:
        parts.append('Options:\n' + '\n'.join(f'({LETTERS[i]}) {o}' for i, o in enumerate(item.options)))
    slot = {'choice': f"one letter from {', '.join(item.choices)}", 'number': 'a number',
            'text': 'your answer'}[item.answer_type]
    parts.append(INSTRUCTIONS[style].format(slot=slot))
    return '\n\n'.join(parts)


class VLM:
    def __init__(self, cfg, device='cuda'):
        self.cfg, self.device = cfg, device
        m = cfg['model']
        self.processor = AutoProcessor.from_pretrained(
            m['name'], min_pixels=m['min_pixels'], max_pixels=m['max_pixels'], use_fast=False)
        self.processor.tokenizer.padding_side = 'left'
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            m['name'], torch_dtype=getattr(torch, m['dtype']), attn_implementation='sdpa',
            device_map=device).eval()
        self.image_token_id = self.model.config.image_token_id
        self.eos_ids = [self.processor.tokenizer.convert_tokens_to_ids(t)
                        for t in ('<|im_end|>', '<|endoftext|>')]
        self.pad_id = self.processor.tokenizer.pad_token_id

    @property
    def llm_layers(self):
        return self.model.model.layers

    @property
    def vision_blocks(self):
        return self.model.visual.blocks

    def encode(self, questions, images=None, **image_kwargs):
        """Tokenize a batch of user turns. images=None gives the image-free prompt."""
        texts = []
        for q in questions:
            content = [{'type': 'image'}] if images is not None else []
            content.append({'type': 'text', 'text': q})
            texts.append(self.processor.apply_chat_template(
                [{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True))
        return self.encode_texts(texts, images, **image_kwargs)

    def encode_texts(self, texts, images=None, **image_kwargs):
        out = self.processor(text=texts, images=images, padding=True, return_tensors='pt',
                             **image_kwargs)
        return dict(out.to(self.device))
