"""QM9 ablation. Use separate conditional scales for object selection and XYZ."""
from copy import deepcopy
import torch
from src.joint_scalar import LOG_SQRT_2PI
from models import Affine


class SplitSigma(Affine):
    def __init__(self, vocab):
        super().__init__(vocab)
        # The original scale handles type and symbol selection. Start the
        # independent coordinate head at the same function without changing RNG.
        self.xyz_log_sigma = torch.nn.Parameter(self.log_sigma.detach().clone())
        self.xyz_sigma_delta = deepcopy(self.sigma_delta)

    def forward(self, tokens, values, numeric, cache=None, *, use_cache=False):
        h, kv = self.contextualize(tokens, values, numeric, cache, use_cache=use_cache)
        slot = self.log_sigma + self.sigma_delta(h)
        xyz = self.xyz_log_sigma + self.xyz_sigma_delta(h)
        # Affine.predict samples with exp(last channel).
        return torch.cat((self.query(h), slot, xyz), dim=-1), kv

    def joint_masses(self, r):
        # JointDecoder.nll uses the last two return values for the conditional
        # density given XYZ only. The integrated XYZ class logit uses slot sigma.
        masses, mean, _, _ = super().joint_masses(r[..., :-1])
        xyz = r[..., -1]
        return masses, mean, self.affine_dim * (xyz + LOG_SQRT_2PI), torch.exp(-2 * xyz)
