from contextlib import nullcontext


class Intervention:
    """No-op intervention = the baseline. Subclasses override only what they need."""

    def __init__(self, vlm, params, seed):
        self.vlm, self.p, self.seed = vlm, params, seed

    def begin(self, inputs):
        """Called once per batch before prefill."""

    def main_branch(self):
        """Context manager wrapped around every forward pass of the main branch."""
        return nullcontext()

    def contrast_inputs(self, inputs, questions, item_ids):
        """Model inputs of the second branch, or None for single-branch decoding."""
        return None

    def combine(self, logits, contrast_logits):
        raise NotImplementedError

    def choose(self, logits):
        """Last step before the argmax; only the random control changes it."""
        return logits

    def remove(self):
        """Undo all model modifications."""
