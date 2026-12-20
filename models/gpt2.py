import math

import torch
from torch import Tensor, nn

from models.causal_attention import CausalAttention
from models.transformer import TransformerBlock

class GPT2(nn.Module):

    def __init__(self, num_layers: int, vocab_size: int, hidden_size: int, num_heads: int,  context_size: int, 
                 expand_size: int, attention: nn.Module=CausalAttention, act:nn.Module=nn.GELU, embed_drop: float=0.1,
                 attn_drop: float=0.1, out_drop: float=0.1, ffn_drop: float=0.1, head_norm:bool=True, tie_weights:bool=True,
                 head_bias=True, bias:bool=True):
        super().__init__()
        self.num_layers = num_layers
        self.vocab_embed = nn.Embedding(vocab_size, hidden_size)
        self.pos_embed = nn.Embedding(context_size, hidden_size)
        self.embed_drop = nn.Dropout(embed_drop)

        self.tfm_blocks = nn.ModuleList([TransformerBlock(
                hidden_size=hidden_size, num_heads=num_heads,
                context_size=context_size, expand_size=expand_size,
                attention=attention, act=act, bias=bias,
                attn_drop=attn_drop, out_drop=out_drop,
                ffn_drop=ffn_drop)
            for _ in range(num_layers)])
        
        # optional pre-head normalization
        if head_norm:
            self.head_norm = nn.LayerNorm(hidden_size)
        else:
            self.head_norm = nn.Identity()

        # predicts the next token in the sequence
        self.head = nn.Linear(hidden_size, vocab_size, bias=head_bias)
        if tie_weights:
            self.head.weight = self.vocab_embed.weight

        pos = torch.arange(0, context_size, dtype=torch.long)
        self.register_buffer('pos', pos, persistent=False)

        self.apply(self._init_weights)

        # needed to run after as needs named parameters to see the name of the fc2 param 
        for name, param in self.named_parameters():
            if name.endswith(('fc2.weight', 'weights_out.weight')):
                torch.nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * self.num_layers))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            if module._get_name() == 'fc2':
                # GPT-2 style FFN init
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02/math.sqrt(2 * self.num_layers))
            else:
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x: Tensor):
        tokens = self.vocab_embed(x)
        pos = self.pos_embed(self.pos[:x.shape[1]])

        x = self.embed_drop(tokens + pos)

        for block in self.tfm_blocks:
            x = block(x)

        # post norm
        x = self.head_norm(x)
        return self.head(x)

