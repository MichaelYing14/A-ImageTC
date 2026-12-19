"""Fuse adapter tokens at the input of a zero-based Qwen3-VL vision block."""

import math
from contextlib import contextmanager

from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel


@contextmanager
def injection(vision, layer, tokens, alpha=0.1):
    """Scope the residual and the distillation target to a single forward pass."""
    if type(layer) is not int or not 0 <= layer < len(vision.blocks):
        raise ValueError("start_layer_index is outside the vision tower")
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative")
    boundary = []

    def fuse(module, args):
        hidden, *extra = args
        if tokens is not None:
            if tokens.shape != hidden.shape or tokens.device != hidden.device:
                raise ValueError("Adapter and Qwen tokens must have identical shapes and devices")
            hidden = hidden + alpha * tokens
        boundary.append(hidden)
        return (hidden, *extra)

    handle = vision.blocks[layer].register_forward_pre_hook(fuse)
    try:
        yield boundary
    finally:
        handle.remove()


class TrainingVision(Qwen3VLVisionModel):
    """Return the two training features without changing the pretrained model layout."""

    def features(self, pixels, grid, layer, tokens=None, alpha=0.1):
        before_merge = []

        def capture(module, args):
            before_merge.append(args[0])

        handle = self.merger.register_forward_pre_hook(capture)
        try:
            with injection(self, layer, tokens, alpha) as boundary:
                self(pixels, grid_thw=grid)
            return boundary[0], before_merge[0]
        finally:
            handle.remove()
