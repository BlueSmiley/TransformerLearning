import math

import torch
from torch import BoolTensor, Tensor, nn

class CrossAttention(nn.Module):

    def __init__(self, hidden_size: int, num_heads: int, context_size: int, attn_drop: float = 0.1,
                 out_drop: float = 0.1, bias: bool = True):
        assert hidden_size % num_heads == 0
        super().__init__()

        self.num_heads = num_heads
        causal_mask = torch.triu(torch.ones([context_size, context_size], dtype=torch.bool), diagonal=1)
        self.register_buffer('causal_mask', causal_mask.view(1, 1, context_size, context_size))

        # linear layer to project queries from decoder input
        self.Wq = nn.Linear(hidden_size, hidden_size, bias=bias)
        # linear layer to project keys and values from encoder output
        self.Wkv = nn.Linear(hidden_size, hidden_size * 2, bias=bias)

        self.weights_out = nn.Linear(hidden_size, hidden_size, bias=bias)

        # attention dropout layer to prevent overfitting
        self.attn_drop = nn.Dropout(attn_drop)
        # final output dropout layer to prevent overfitting
        self.out_drop = nn.Dropout(out_drop)

    def forward(self, x: Tensor, y: Tensor, mask: BoolTensor = None): 
        batch_size, sequence_len, input_dim = x.shape
        # batch size (B), num_heads (NH), sequence length (S), head size (HS)
        q = self.Wq(x).reshape(batch_size, sequence_len, self.num_heads, input_dim//self.num_heads).transpose(1, 2)
        # split into keys and values of shape (B, NH, S, HS) from encoder output
        y = self.Wkv(y).reshape(batch_size, sequence_len, 2, self.num_heads, input_dim//self.num_heads)
        k, v = y.transpose(3, 1).unbind(dim=2)
        # (B, NH, S, S) = (B, NH, S, HS) @ (B, NH, HS, S)
        attn = q @ k.transpose(-2, -1)
        # normalisation to prevent the std deviation of the summed attentions blowing up
        attn = attn / math.sqrt(k.size(-1))

        # reshape and mask attention scores
        combined_mask = self.causal_mask[:, :, :sequence_len, :sequence_len]
        # optional padding mask (B, S): True marks positions to ignore
        if mask is not None:
            combined_mask = combined_mask | mask.view(batch_size, 1, 1, sequence_len)
        attn = attn.masked_fill(combined_mask, float('-inf'))

        attn = attn.softmax(dim=-1)

        attn = self.attn_drop(attn)

        # (B, NH, S, HS)
        proportional_v = attn @ v

        # transpose heads & sequence then reshape back to (batch size, Sequence length, input_dim)
        proportional_v = proportional_v.transpose(1, 2).reshape(batch_size, sequence_len, input_dim)

        # apply final linear layer to get output (B, S, C)
        return self.out_drop(self.weights_out(proportional_v))