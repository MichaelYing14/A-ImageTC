import torch
import torch.nn as nn
from transformers.models.siglip2.modeling_siglip2 import Siglip2MultiheadAttentionPoolingHead
from transformers.models.siglip2.configuration_siglip2 import Siglip2VisionConfig


class MAP_Head(nn.Module):
    def __init__(self, config: Siglip2VisionConfig):
        super().__init__()
        embed_dim = config.hidden_size
        self.post_layernorm = nn.LayerNorm(embed_dim, eps=config.layer_norm_eps)
        self.head = Siglip2MultiheadAttentionPoolingHead(config)

    def forward(self, last_hidden_state):
        last_hidden_state = last_hidden_state.to(torch.float32)
        last_hidden_state = self.post_layernorm(last_hidden_state)
        pooler_output = self.head(last_hidden_state)
        pooler_output = pooler_output.to(torch.bfloat16)
        return pooler_output
