"""Single continuous subspace decoder retained for the QM9 models."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .model import Block


LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)
PAD, EOS = 0, 5


class JointDecoder(nn.Module):
    def __init__(self, width=96, heads=4, layers=3, ff_width=314, *, conditional_sigma=False,
                 affine_dim=None, vocab_size, output_ids,
                 max_positions=256):
        super().__init__()
        self.symbols = nn.Embedding(vocab_size, width)
        nn.init.normal_(self.symbols.weight, std=0.05)
        self.affine_dim = affine_dim
        if affine_dim is None:
            self.offset = nn.Parameter(torch.zeros(width - 1))
        else:
            if not 1 <= affine_dim <= width:
                raise ValueError("The object dimension must be between 1 and the embedding width.")
            self.offset = nn.Parameter(torch.zeros(width))
            self.directions = nn.Parameter(torch.eye(width, affine_dim))
        self.log_sigma = nn.Parameter(torch.tensor(math.log(0.10)))
        self.blocks = nn.ModuleList(Block(width, heads, ff_width, embedding_values=True) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.query = nn.Linear(width, width)
        self.sigma_delta = nn.Linear(width, 1, bias=False) if conditional_sigma else None
        if conditional_sigma:
            nn.init.zeros_(self.sigma_delta.weight)
        head_width = width // heads
        freq = 10000 ** (-torch.arange(0, head_width, 2) / head_width)
        phase = torch.outer(torch.arange(max_positions), freq)
        self.register_buffer("cos", phase.cos(), persistent=False)
        self.register_buffer("sin", phase.sin(), persistent=False)
        allowed = torch.zeros(vocab_size, dtype=torch.bool)
        allowed[output_ids] = True
        self.register_buffer("allowed", allowed, persistent=False)

    def scale_metrics(self):
        name = "sigma_intercept_exp" if self.sigma_delta is not None else "sigma_normalized"
        return {name: self.log_sigma.detach().exp().item()}

    loss_name = "joint_nll"

    def basis(self):
        """Orthonormal columns shared by the object embedding and its inverse."""
        if self.affine_dim == 1:
            return F.normalize(self.directions, dim=0)
        q, r = torch.linalg.qr(self.directions, mode="reduced")
        return q * r.diagonal().sign()

    def embed(self, tokens, values, numeric):
        if self.affine_dim is None:
            # Fixed first coordinate used by the original scalar checkpoints.
            encoded = torch.cat((values.unsqueeze(-1), self.offset.expand(*values.shape, -1)), dim=-1)
        else:
            coords = values.unsqueeze(-1) if self.affine_dim == 1 else values
            encoded = self.offset + coords @ self.basis().T
        return torch.where(numeric.unsqueeze(-1), encoded, self.symbols(tokens))

    def contextualize(self, tokens, values, numeric, cache=None, *, use_cache=False, last_kv=False):
        embedding = self.embed(tokens, values, numeric)
        start = 0 if cache is None else cache[0][0].size(2)
        stop = start + tokens.size(1)
        rope = self.cos[start:stop], self.sin[start:stop]
        hidden = embedding
        next_cache = []
        for index, block in enumerate(self.blocks):
            state = None if cache is None else cache[index]
            keep = use_cache or (last_kv and index == len(self.blocks) - 1)
            hidden, updated, _ = block(hidden, state, keep, rope, value_embedding=embedding)
            if keep:
                next_cache.append(updated)
        if use_cache:
            hidden = hidden[:, -1:]
        return self.norm(hidden), next_cache

    def forward(self, tokens, values, numeric, cache=None, *, use_cache=False):
        context, next_cache = self.contextualize(tokens, values, numeric, cache, use_cache=use_cache)
        r = self.query(context)
        if self.sigma_delta is not None:
            r = torch.cat((r, self.log_sigma + self.sigma_delta(context)), dim=-1)
        return r, next_cache

    def joint_masses(self, r):
        # All logits omit the same term -||r||²/(2σ²), which cancels.
        log_sigma = self.log_sigma
        if self.sigma_delta is not None:
            r, log_sigma = r[..., :-1], r[..., -1]
        inverse_variance = torch.exp(-2 * log_sigma)
        prototypes = self.symbols.weight
        symbols = (r @ prototypes.T - 0.5 * prototypes.square().sum(-1)) * inverse_variance.unsqueeze(-1)
        symbols = symbols.masked_fill(~self.allowed, -torch.inf)
        if self.affine_dim is None:
            mean = r[..., 0]
            shift = r[..., 1:] @ self.offset
            projected_sq = mean.square()
        else:
            coords = (r - self.offset) @ self.basis()
            mean = coords.squeeze(-1) if self.affine_dim == 1 else coords
            shift = r @ self.offset
            projected_sq = coords.square().sum(-1)
        # After removing the common term, integrate over the affine subspace.
        continuous = (shift - 0.5 * self.offset.square().sum() + 0.5 * projected_sq) * inverse_variance
        log_width = log_sigma + LOG_SQRT_2PI
        if self.affine_dim is not None:
            log_width = self.affine_dim * log_width
        masses = torch.cat((symbols, (continuous + log_width).unsqueeze(-1)), dim=-1)
        return masses, mean, log_width, inverse_variance

    def conditional_nll(self, squared, log_width, inverse_variance):
        return log_width + 0.5 * squared * inverse_variance

    def nll(self, r, labels, values, numeric):
        masses, mean, log_width, inverse_variance = self.joint_masses(r)
        indices = torch.where(numeric, self.symbols.num_embeddings, labels)
        indices = indices.masked_fill(~numeric & labels.eq(PAD), EOS)
        target_mass = masses.gather(-1, indices.unsqueeze(-1)).squeeze(-1)
        squared = (values - mean).square()
        if self.affine_dim is not None and self.affine_dim > 1:
            squared = squared.sum(-1)
        correction = self.conditional_nll(squared, log_width, inverse_variance)
        loss = torch.logsumexp(masses, dim=-1) - target_mass + torch.where(numeric, correction, 0.)
        return loss, masses, mean
