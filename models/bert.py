import math

import torch
from torch import Tensor, nn

class BERT(nn.Module):
    def __init__(self, attention:nn.Module=BidirectionalAttention, num_layers: int, vocab_size: int, hidden_size: int, num_heads: int,  context_size: int, 
                 expand_size: int, act:nn.Module=nn.GELU, embed_drop: float=0.1,
                 attn_drop: float=0.1, out_drop: float=0.1, ffn_drop: float=0.1, head_norm:bool=True, tie_weights:bool=True,
                 head_bias=True, bias:bool=True):
        
        self.vocab_embed = nn.Embedding(vocab_size, hidden_size)
        # swap out positional embeddings for encodings
        self.pos_encode = PositionalEncoding(context_size, hidden_size)
        self.embed_drop = nn.Dropout(embed_drop)

        self.tfm_blocks = nn.ModuleList([TransformerBlock(
                hidden_size=hidden_size, num_heads=num_heads,
                context_size=context_size, expand_size=expand_size,
                attention=attention, act=act, bias=bias,
                attn_drop=attn_drop, out_drop=out_drop,
                ffn_drop=ffn_drop)
            for _ in range(num_layers)])

        if head_norm:
            self.head_norm = nn.LayerNorm(hidden_size)
        else:
            self.head_norm = nn.Identity()

        self.head = nn.Linear(hidden_size, vocab_size, bias=head_bias)

        if tie_weights:
            self.head.weight = self.vocab_embed.weight

        self.apply(self._init_weights)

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

    