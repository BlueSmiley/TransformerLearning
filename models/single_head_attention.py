import math

from torch import Tensor, nn

class SingleHeadAttention(nn.Module):
    def __init__(self, hidden_size: int, bias: bool = True):
        super().__init__()
        # Take this as one big vector adn just slice it into the constituents for efficiecny
        # linear auto initialises small numbers
        self.weights_qkv = nn.Linear(hidden_size, (hidden_size//4)*3, bias=bias)
        self.weights_out = nn.Linear(hidden_size//4, hidden_size, bias=bias)

    def forward(self, x: Tensor): 
        batch_size, sequence_len, input_dim = x.shape
        q, k, v = self.weights_qkv(x).reshape(batch_size, sequence_len, 3, input_dim//4).unbind(dim=2)
        # transpose last two dims. First dim is batchssize which is just for efficiecny and doesn't matter
        # (B, S, S) = (B, S, HS) @ (B, HS, S) where B = batch size, S = seq len HS= head size
        attn = q @ k.transpose(-2, -1)
        # normalisation to prevent the std deviation of the summed attentions blowing up
        attn = attn / math.sqrt(k.size(-1))
        attn = attn.softmax(dim=-1)
        x = attn @ v

        # apply final linear layer to get output (B, S, C)
        return self.weights_out(x)