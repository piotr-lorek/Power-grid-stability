"""The course MLP: one hidden layer, sigmoid output.

``hidden = Linear(in_dim, hidden)`` -> ReLU -> ``output = Linear(hidden, 1)``
-> sigmoid inside ``forward``. The width is a parameter, so the same class
serves the baseline (16) and tuning.
"""

from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.hidden = nn.Linear(in_dim, hidden)
        self.output = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.output(torch.relu(self.hidden(x))))
