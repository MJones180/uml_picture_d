# `llowfs_res_mlp_5` network { 50 -> 23 }.
# Based on `llowfs_res_mlp_1_linear_path_silu_pin_zero`
# Trainable parameters: 1,368,236
import numpy as np
import torch
from torch import nn

# ==============================================================================
# CONFIG OPTIONS
# ==============================================================================
# Number of input neurons
IN_DIM = 50
# Number of output neurons
OUT_DIM = 23
# Number of neurons expanded out to
OUTER_DIM = 512
# Number of neurons for the bottleneck
INNER_DIM = 128
# LayerScale starting value
GAMMA_INIT = 0.1
# Number of blocks
DEPTH = 10


# Also known as Stochastic Depth
class DropPath(nn.Module):
    def __init__(self, drop_prob):
        super().__init__()
        self.drop_prob = drop_prob
        self.keep_prob = 1 - drop_prob

    def forward(self, x):
        if self.drop_prob == 0 or not self.training:
            return x
        keep_rows = torch.rand((x.shape[0], 1), dtype=x.dtype, device=x.device)
        keep_rows = (keep_rows + self.keep_prob).floor_()
        return x.div(self.keep_prob) * keep_rows


class BottleneckResidualBlock(nn.Module):
    def __init__(self, dropout, drop_path_prob):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(OUTER_DIM),
            nn.SiLU(),
            nn.Linear(OUTER_DIM, INNER_DIM, bias=False),
            nn.BatchNorm1d(INNER_DIM),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(INNER_DIM, OUTER_DIM, bias=False),
        )
        self.gamma = nn.Parameter(torch.full((OUTER_DIM,), GAMMA_INIT))
        self.drop_path = DropPath(drop_path_prob)

    def forward(self, x):
        return x + self.drop_path(self.gamma * self.block(x))


class Network(nn.Module):
    def example_input():
        return torch.rand((2, IN_DIM))

    def __init__(self, dropout=0.0, dp_max_prob=0.0):
        super().__init__()
        dropout = float(dropout)
        dp_max_prob = float(dp_max_prob)
        print(f'[Network] Dropout: {dropout}')
        print(f'[Network] DP Max Prob: {dp_max_prob}')
        # DropPath probabilities linearly increase from the first to last layer
        dp_probs = np.linspace(0, dp_max_prob, DEPTH)
        self.input = nn.Sequential(
            nn.Linear(IN_DIM, OUTER_DIM, bias=False),
            nn.BatchNorm1d(OUTER_DIM),
        )
        self.blocks = nn.Sequential(
            *[
                BottleneckResidualBlock(dropout, dp_probs[layer_idx])
                for layer_idx in range(DEPTH)
            ]
        )
        self.output = nn.Linear(OUTER_DIM, OUT_DIM)
        self.linear = nn.Linear(IN_DIM, OUT_DIM)
        # Only works with STD-normalized data (no mean normalization allowed)
        self.register_buffer('x0', torch.zeros(1, IN_DIM))
        # Cached f(x0) for eval mode
        self.register_buffer('_zero_out', None, persistent=False)

    def train(self, mode=True):
        self._zero_out = None
        return super().train(mode)

    def load_state_dict(self, *args, **kwargs):
        self._zero_out = None
        return super().load_state_dict(*args, **kwargs)

    def _forward(self, x):
        return self.linear(x) + self.output(self.blocks(self.input(x)))

    def forward(self, x):
        if self.training:
            # BatchNorm uses batch statistics, so x0 must share the batch for
            # the pin to be exact
            out = self._forward(torch.cat([x, self.x0], dim=0))
            return out[:-1] - out[-1:]
        if self._zero_out is None:
            with torch.no_grad():
                self._zero_out = self._forward(self.x0)
        return self._forward(x) - self._zero_out
