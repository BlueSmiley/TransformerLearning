from torch import Tensor, nn

class FeedForward(nn.Module):
    def __init__(self, hidden_size: int, expand_size:int, act:nn.Module=nn.GELU, drop:float=0.1, bias:bool=True):
        super().__init__()

        self.fc1 = nn.Linear(hidden_size, expand_size, bias=bias)
        self.act = act()
        self.fc2 = nn.Linear(expand_size, hidden_size, bias=bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x:Tensor):
        x = self.fc1(x) 
        x = self.act(x) 
        x = self.fc2(x) 
        x = self.drop(x)
        return x

    