from torch import nn


class DynamicBranch(nn.Module):
    def forward(self, x):
        if x.sum().item() > 0:
            return x * 2
        return -x


class OpaqueDynamicNet(nn.Module):
    def __init__(self, width=8):
        super().__init__()
        self.projection = nn.Linear(width, width)
        self.dynamic = DynamicBranch()
        self.head = nn.Linear(width, 2)

    def forward(self, x):
        return self.head(self.dynamic(self.projection(x)))
