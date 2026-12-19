"""Convert the decoded spatial latent into Qwen3-VL visual tokens."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLVisionBlock,
    Qwen3VLVisionModel,
    Qwen3VLVisionRotaryEmbedding,
)


class Adapter(nn.Module):
    """One vision block with optional per-image, QP-conditioned FiLM."""

    def __init__(self, config, codec="rt", adaptive=False):
        super().__init__()
        if codec not in {"rt", "elic"} or (adaptive and codec != "rt"):
            raise ValueError("Use fixed RT, fixed ELIC or adaptive RT")
        self.config = deepcopy(config)
        self.config._attn_implementation = "sdpa"
        self.hidden_size = width = config.hidden_size
        self.proj = nn.Linear(256 if codec == "rt" else 320, width)
        self.adaptive = adaptive
        if adaptive:
            self.qp_embed = nn.Embedding(5, width)
            self.qp_film = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
            # Preserve the fixed-QP mapping on the first adaptive step.
            nn.init.zeros_(self.qp_film[1].weight)
            nn.init.zeros_(self.qp_film[1].bias)

        self.spatial_merge_size = config.spatial_merge_size
        self.pos_embed = nn.Embedding(config.num_position_embeddings, width)
        self.num_grid_per_side = int(config.num_position_embeddings**0.5)
        self.rotary_pos_emb = Qwen3VLVisionRotaryEmbedding(width // config.num_heads // 2)
        self.adapter_layer = Qwen3VLVisionBlock(self.config)

    def forward(self, x, grid_thw, qp=None):
        batch, _, height, width = x.shape
        if grid_thw.shape != (batch, 3) or not torch.all(
            grid_thw == grid_thw.new_tensor([1, height, width])
        ):
            raise ValueError("The latent and Qwen image grids must match")
        tokens = self.proj(x.flatten(2).transpose(1, 2))
        if self.adaptive:
            if qp is None:
                raise ValueError("Adaptive inference needs the codec QP")
            indices = torch.as_tensor(qp, device=x.device)
            if indices.ndim == 0:
                indices = indices.expand(batch)
            if indices.shape != (batch,) or indices.dtype not in (torch.int32, torch.int64):
                raise ValueError("Provide one integer QP or one per image")
            if ((indices < 0) | (indices > 4)).any():
                raise ValueError("DCVC-RT QP must be between 0 and 4")
            gamma, beta = self.qp_film(self.qp_embed(indices)).chunk(2, dim=-1)
            tokens = tokens * (1 + gamma[:, None]) + beta[:, None]

        # Use the same interpolation and rotary layout as the frozen Qwen tower.
        tokens = tokens.flatten(0, 1) + Qwen3VLVisionModel.fast_pos_embed_interpolate(
            self, grid_thw
        )
        rotary = Qwen3VLVisionModel.rot_pos_emb(self, grid_thw)
        angles = torch.cat([rotary, rotary], dim=-1)
        positions = (angles.cos(), angles.sin())
        offsets = F.pad(grid_thw[:, 1:].prod(1).cumsum(0, dtype=torch.int32), (1, 0))
        tokens = self.adapter_layer(tokens, cu_seqlens=offsets, position_embeddings=positions)
        return tokens.bfloat16(), offsets, positions
