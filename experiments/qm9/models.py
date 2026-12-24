"""333K QM9 backbones. Every decoder step may generate a SMILES token, XYZ or EOS."""
from pathlib import Path
import json
import math
import torch
from torch import nn
from torch.nn import functional as F
from src.model import Block
from src.joint_scalar import JointDecoder
from src.qm9_ablation import Head, SPECIAL, PAD, COORD as ALPHA, XYZ, EOS, BOS, PROP
from src.qm9_joint import prepare

HERE = Path(__file__).resolve().parent
W, HEADS, LAYERS = 72, 3, 3
FF = {"affine":288, "unigenx":288}
NAMES = tuple(FF)


def vocab_for(rows):
    tokens = SPECIAL + ["<unk>"] + sorted({s for _,_,seq,_ in rows for s in seq})
    # Interleaved data never use the staged separator. Its ID marks scalar input only.
    tokens[ALPHA] = "<alpha_value>"
    return tokens


def records(rows, cfg):
    data = prepare(rows, cfg["vocab"], cfg["alpha_scale"], cfg["xyz_scale"])
    for t, x, _, _ in data:
        t[2] = ALPHA
        x[2] = [x[2][0], 0., 0.]
    return data


def symbols(vocab):
    return [EOS] + [i for i in range(len(SPECIAL),len(vocab)) if vocab[i] != "<unk>"]


class Affine(JointDecoder):
    def __init__(self, vocab):
        super().__init__(width=W, heads=HEADS, layers=LAYERS, ff_width=FF["affine"],
                         conditional_sigma=True, affine_dim=3, vocab_size=len(vocab),
                         output_ids=symbols(vocab), max_positions=256)
        nn.init.orthogonal_(self.directions)
        self.alpha_offset = nn.Parameter(torch.zeros(W))
        self.alpha_direction = nn.Parameter(torch.empty(W,1))
        nn.init.orthogonal_(self.alpha_direction)

    def embed(self, tokens, values, numeric):
        base = super().embed(tokens, values, numeric)
        scalar = self.alpha_offset + values[..., :1] @ F.normalize(self.alpha_direction, dim=0).T
        return torch.where(tokens.eq(ALPHA).unsqueeze(-1), scalar, base)

    def predict(self, t, x, cache=None, use_cache=False):
        r, kv = self(t, x, t.eq(XYZ), cache, use_cache=use_cache)
        masses, mu, _, _ = self.joint_masses(r)
        # Put the integrated coordinate mass at the common XYZ index.
        scores = masses[..., :-1].clone()
        scores[..., XYZ] = masses[..., -1]
        return scores, (mu, r[..., -1:].exp()), kv


class UniGenX(nn.Module):
    """Local UniGenX-style C decoder with a learnable XYZ decision on every step."""
    def __init__(self, vocab):
        super().__init__()
        self.embedding = nn.Embedding(len(vocab), W, padding_idx=PAD)
        self.xyz = nn.Linear(3, W)
        self.alpha = nn.Linear(1, W)
        self.blocks = nn.ModuleList(Block(W, HEADS, FF["unigenx"]) for _ in range(LAYERS))
        self.norm = nn.LayerNorm(W)
        self.logits = nn.Linear(W, len(vocab))
        self.denoise = Head(W, 96)
        allowed = torch.zeros(len(vocab), dtype=torch.bool)
        allowed[symbols(vocab)+[XYZ]] = True
        self.register_buffer("allowed", allowed, persistent=False)
        d = W // HEADS
        phase = torch.outer(torch.arange(256), 10000 ** (-torch.arange(0,d,2)/d))
        self.register_buffer("cos",phase.cos(),persistent=False)
        self.register_buffer("sin",phase.sin(),persistent=False)
        grid = torch.arange(1001,dtype=torch.float64)/1000
        curve = torch.cos((grid+.008)/1.008*math.pi/2).square()
        self.register_buffer("ac",(1-(1-curve[1:]/curve[:-1]).clamp(max=.999)).cumprod(0).float(),persistent=False)

    def predict(self, t, x, cache=None, use_cache=False):
        start = 0 if cache is None else cache[0][0].size(2)
        stop = start + t.size(1)
        rope = self.cos[start:stop], self.sin[start:stop]
        h = torch.where(t.eq(XYZ).unsqueeze(-1), self.xyz(x), self.embedding(t))
        h = torch.where(t.eq(ALPHA).unsqueeze(-1), self.alpha(x[..., :1]), h)
        kv = []
        for i, blk in enumerate(self.blocks):
            h, pair, _ = blk(h, None if cache is None else cache[i], use_cache, rope)
            if use_cache:
                kv.append(pair)
        h = self.norm(h[:, -1:] if use_cache else h)
        return self.logits(h).masked_fill(~self.allowed, -torch.inf), (h,), kv


