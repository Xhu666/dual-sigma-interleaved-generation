import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.modulation = nn.Linear(width, 3 * width)
        self.mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, hidden, condition):
        shift, scale, gate = self.modulation(F.silu(condition)).chunk(3, dim=-1)
        hidden_norm = self.norm(hidden) * (1 + scale) + shift
        return hidden + gate * self.mlp(hidden_norm)


def ddpm_step_coefficients(alpha, next_alpha):
    """Gaussian posterior coefficients for the jump to the next sampled level."""
    jump_alpha = alpha / next_alpha
    beta = 1 - jump_alpha
    normalizer = 1 - alpha
    mean_clean = math.sqrt(next_alpha) * beta / normalizer
    mean_current = math.sqrt(jump_alpha) * (1 - next_alpha) / normalizer
    variance = beta * (1 - next_alpha) / normalizer
    return mean_clean, mean_current, variance
