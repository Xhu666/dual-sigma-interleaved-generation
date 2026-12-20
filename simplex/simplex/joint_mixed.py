"""Affine decoders for symbols, a scalar line and a 2-D coordinate plane."""

from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F

from .joint_scalar import LOG_SQRT_2PI, JointDecoder
from .solver import ACTIONS, PREFIX

SYMBOLS = ("<PAD>", "<BOS>", *ACTIONS, "RETURN", "<EOS>")
TOKEN_ID = {token: i for i, token in enumerate(SYMBOLS)}
PAD, EOS = TOKEN_ID["<PAD>"], TOKEN_ID["<EOS>"]
# These two indices select integrated masses. They have no vocabulary embeddings.
SCALAR, POINT = len(SYMBOLS), len(SYMBOLS) + 1
MAX_POSITIONS = 128


class MixedDecoder(JointDecoder):
    def __init__(self, *, width=96, ff_width=314, layers=3, heads=4):
        super().__init__(width=width, ff_width=ff_width, layers=layers, heads=heads,
                         conditional_sigma=True, affine_dim=1, vocab_size=len(SYMBOLS),
                         output_ids=list(range(2, len(SYMBOLS))), max_positions=MAX_POSITIONS)
        nn.init.orthogonal_(self.directions)
        self.point_offset = nn.Parameter(torch.zeros(width))
        self.point_directions = nn.Parameter(torch.empty(width, 2))
        nn.init.orthogonal_(self.point_directions)

    def point_basis(self):
        # Two columns of thin QR with positive diagonal, using only vector ops.
        first, second = self.point_directions.unbind(1)
        u = F.normalize(first, dim=0)
        v = F.normalize(second - (u * second).sum() * u, dim=0)
        return torch.stack((u, v), dim=1)

    def embed(self, tokens, values, numeric):
        base = super().embed(tokens.masked_fill(numeric, PAD), values[..., 0], tokens.eq(SCALAR))
        coords = self.point_offset + values @ self.point_basis().T
        return torch.where(tokens.eq(POINT).unsqueeze(-1), coords, base)

    def forward(self, tokens, values, cache=None, *, use_cache=False):
        return super().forward(tokens, values, tokens.ge(SCALAR), cache, use_cache=use_cache)

    def joint_masses(self, r):
        # The parent provides the discrete terms and the 1-D integral, without
        # the common -||query||² / (2 sigma²). Use the same convention for 2-D.
        base, scalar, log_width, precision = super().joint_masses(r)
        query, offset = r[..., :-1], self.point_offset
        point = (query - offset) @ self.point_basis()
        height = query @ offset - .5 * offset.square().sum() + .5 * point.square().sum(-1)
        plane = height * precision + 2 * log_width
        masses = torch.cat((base, plane.unsqueeze(-1)), dim=-1)
        return masses, scalar, point, log_width, precision

    def nll(self, r, labels, truth):
        masses, scalar, point, log_width, precision = self.joint_masses(r)
        index = labels.masked_fill(labels.eq(PAD), EOS)
        selected = masses.gather(-1, index.unsqueeze(-1)).squeeze(-1)
        line_nll = log_width + .5 * (truth[..., 0] - scalar).square() * precision
        plane_nll = 2 * log_width + .5 * (truth - point).square().sum(-1) * precision
        conditional = torch.where(labels.eq(SCALAR), line_nll,
                                  torch.where(labels.eq(POINT), plane_nll, 0.))
        loss = torch.logsumexp(masses, -1) - selected + conditional
        return loss.masked_fill(labels.eq(PAD), 0.), masses, scalar, point

    def teacher_forced(self, tokens, values):
        # The final input object predicts the first target. Padding is on the right.
        r, _ = self(tokens[:, :-1], values[:, :-1])
        return self.nll(r[:, PREFIX - 1:], tokens[:, PREFIX:], values[:, PREFIX:])


class SplitSigmaDecoder(MixedDecoder):
    """Separate object choice from conditional scalar and point uncertainty."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Match the original function at initialization without tying parameters.
        self.value_log_sigma = nn.Parameter(self.log_sigma.detach().clone())
        self.value_sigma_delta = deepcopy(self.sigma_delta)

    def forward(self, tokens, values, cache=None, *, use_cache=False):
        h, kv = self.contextualize(tokens, values, tokens.ge(SCALAR), cache, use_cache=use_cache)
        slot = self.log_sigma + self.sigma_delta(h)
        value = self.value_log_sigma + self.value_sigma_delta(h)
        return torch.cat((self.query(h), slot, value), dim=-1), kv

    def joint_masses(self, r):
        # Both integrated masses use the slot scale. The last two return values
        # enter only the 1-D or 2-D conditional Gaussian term of MixedDecoder.nll.
        masses, scalar, point, _, _ = super().joint_masses(r[..., :-1])
        log_value = r[..., -1]
        return masses, scalar, point, log_value + LOG_SQRT_2PI, torch.exp(-2 * log_value)

    def scale_metrics(self):
        return dict(slot_sigma_intercept_exp=self.log_sigma.detach().exp().item(),
                    value_sigma_intercept_exp=self.value_log_sigma.detach().exp().item())
