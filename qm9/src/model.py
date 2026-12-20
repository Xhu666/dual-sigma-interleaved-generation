"""Shared causal RoPE backbone for the simplex and QM9 models."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def apply_rope(tensor, cos, sin):
    left, right = tensor.chunk(2, dim=-1)
    return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)


def decode_affine_readback(readback, encoder):
    """Recover a full-rank affine encoder's input from its readout vector."""
    weight = encoder.weight
    if weight.shape[1] == 1:
        inverse = weight.T / weight.square().sum()
    else:
        inverse = torch.linalg.solve(weight.T @ weight, weight.T)
    return F.linear(readback - encoder.bias, inverse)


class ConstrainedNorm(nn.Module):
    """Keep the shared coordinates linear and put the remaining norm in their orthogonal complement."""

    def __init__(self, scale: float):
        super().__init__()
        self.scale = scale

    def forward(self, h, basis):
        coordinates = h @ basis
        numeric = coordinates @ basis.T
        rest = h - h.mean(dim=-1, keepdim=True) - numeric
        rest_sq = rest.square().sum(dim=-1, keepdim=True)
        remaining = h.size(-1) - self.scale**2 * coordinates.square().sum(dim=-1, keepdim=True)
        if not ((remaining > 0) & (rest_sq > 1e-12)).all():
            raise ValueError("Constrained normalization needs positive remaining norm and nonzero complement")
        return self.scale * numeric + rest * (remaining / rest_sq).sqrt()


def make_norm(width, layer_norm, constraint_scale):
    if constraint_scale is not None:
        return ConstrainedNorm(constraint_scale)
    return nn.LayerNorm(width) if layer_norm else nn.Identity()


class Block(nn.Module):
    def __init__(self, width: int, heads: int, ff_width: int | None = None, *,
                 embedding_values=False, layer_norm=True, constraint_scale=None):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.attention_norm = make_norm(width, layer_norm, constraint_scale)
        self.qkv = nn.Linear(width, 3 * width)
        self.value_gate = None
        self.attention_out = nn.Linear(2 * width if embedding_values else width, width)
        self.ff_norm = make_norm(width, layer_norm, constraint_scale)
        inner = 4 * width if ff_width is None else ff_width
        self.ff = nn.Sequential(nn.Linear(width, inner), nn.GELU(), nn.Linear(inner, width))

    def forward(self, x, previous=None, use_cache=False, rope=None, *, value_embedding=None, norm_basis=None):
        batch, length, width = x.shape
        norm_args = () if norm_basis is None else (norm_basis,)
        normalized = self.attention_norm(x, *norm_args)
        q, k, v = self.qkv(normalized).view(
            batch, length, 3, self.heads, self.head_width
        ).permute(2, 0, 3, 1, 4).unbind(0)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        if value_embedding is not None:
            if self.value_gate is not None:
                gate = self.value_gate(normalized).view(batch, length, self.heads, self.head_width)
                v = v * gate.transpose(1, 2)
            payload = value_embedding.reshape(batch, length, self.heads, self.head_width).transpose(1, 2)
            v = torch.cat((v, payload), dim=-1)
        if previous is not None:
            k = torch.cat((previous[0], k), dim=2)
            v = torch.cat((previous[1], v), dim=2)

        # Cached calls append one position, which can see every cached key.
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=previous is None)
        x = x + self.attention_out(attended.transpose(1, 2).reshape(batch, length, -1))
        x = x + self.ff(self.ff_norm(x, *norm_args))
        cache = (k, v) if use_cache else None
        return x, cache, None
