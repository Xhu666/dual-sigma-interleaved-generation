"""Character-level decoder-only control for short-budget Nelder–Mead traces."""

from collections import defaultdict
from itertools import groupby
import json
import math
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import training_rows
from .runtime import check_memory, setup
from .joint_mixed import SYMBOLS, PAD, EOS
from .model import Block
from .solver import PREFIX
from train_fixed import learning_rate

VOCAB = SYMBOLS + tuple("0123456789.-+e, ")
IDS = {s: i for i, s in enumerate(VOCAB)}
MAX_LENGTH = 1024
WIDTH, HEADS, LAYERS, INNER = 96, 4, 3, 371
MICRO = 64


def literal(value):
    return str(value) if isinstance(value, int) else f"{value:.5f}"


def encode(row):
    """Separate adjacent numeric objects by a space, x and y by a comma."""
    ids = []
    previous_number = False
    for i, x in enumerate(row):
        if i == PREFIX:
            ids.append(IDS[" "])
            start = len(ids)
            previous_number = False
        if isinstance(x, str):
            ids.append(IDS[x])
            previous_number = False
        else:
            if previous_number:
                ids.append(IDS[" "])
            text = ",".join(map(literal, x)) if isinstance(x, list) else literal(x)
            ids.extend(map(IDS.__getitem__, text))
            previous_number = True
    if len(row) == PREFIX:
        ids.append(IDS[" "])
        return ids, len(ids)
    return ids, start


def decode(ids):
    """Keep malformed literals visible to the shared grammar and replay checker."""
    trace = []
    for numeric, tokens in groupby(ids, lambda t: t >= len(SYMBOLS)):
        if not numeric:
            trace.extend(VOCAB[t] for t in tokens)
            continue
        for literal in "".join(VOCAB[t] for t in tokens).split(" "):
            try:
                values = list(map(float, literal.split(",")))
            except ValueError:
                values = []
            if len(values) not in (1, 2) or not all(map(math.isfinite, values)):
                trace.append("<INVALID>")
            else:
                trace.append(values[0] if len(values) == 1 else values)
    return trace


class Decoder(nn.Module):
    def __init__(self, width=WIDTH, ff_width=INNER):
        super().__init__()
        self.embedding = nn.Embedding(len(VOCAB), width)
        self.blocks = nn.ModuleList(Block(width, HEADS, ff_width) for _ in range(LAYERS))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, len(VOCAB))
        d = width // HEADS
        phase = torch.outer(torch.arange(MAX_LENGTH), 10000 ** (-torch.arange(0, d, 2) / d))
        self.register_buffer("cos", phase.cos(), persistent=False)
        self.register_buffer("sin", phase.sin(), persistent=False)

    def forward(self, tokens, cache=None, *, use_cache=False):
        start = 0 if cache is None else cache[0][0].size(2)
        stop = start + tokens.size(1)
        rope = self.cos[start:stop], self.sin[start:stop]
        h = self.embedding(tokens)
        updated = []
        for i, block in enumerate(self.blocks):
            h, kv, _ = block(h, None if cache is None else cache[i], use_cache, rope)
            if use_cache:
                updated.append(kv)
        if use_cache:
            h = h[:, -1:]
        return self.head(self.norm(h)), updated


def training_groups(cfg):
    groups = defaultdict(list)
    for row in training_rows(cfg["training_samples"], cfg["training_seed"]):
        ids, start = encode(row)
        groups[math.ceil(len(row)/16)].append((np.asarray(ids, dtype=np.uint8), start))
    return [groups[k] for k in sorted(groups)]


def batches(groups, size, seed):
    # Same object-length buckets, shuffle and effective batches as simplex.data.Batches.
    rng = Random(seed)
    batches = []
    for group in groups:
        indices = list(range(len(group)))
        rng.shuffle(indices)
        batches.extend((group, indices[i:i+size]) for i in range(0, len(group), size))
    rng.shuffle(batches)
    for group, indices in batches:
        yield sorted((group[i] for i in indices), key=lambda r: len(r[0]))


def pack(group, device):
    length = math.ceil(max(len(t) - 1 for t, _ in group) / 64) * 64
    x = np.full((len(group), length), PAD, dtype=np.int64)
    y = np.full_like(x, PAD)
    for i, (ids, start) in enumerate(group):
        x[i, :len(ids)-1] = ids[:-1]
        y[i, start-1:len(ids)-1] = ids[start:]
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def train(size, device, output):
    base = Path(__file__).resolve().parents[1]
    cfg = json.loads((base / "baselines" / "discrete-5dp" / size / "config.json").read_text())
    width, inner = cfg["width"], cfg["ff_width"]
    cfg["device"] = device
    setup(device)
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(cfg['seed'])
    model = Decoder(width, inner).to(device)
    groups = training_groups(cfg)
    batch = cfg['batch_size']
    per = sum(math.ceil(len(g)/batch) for g in groups)
    assert per == cfg['steps_per_epoch']
    steps = per * cfg['epochs']
    cfg.update(ff_width=inner, width=width, heads=HEADS, layers=LAYERS,
               parameters=sum(p.numel() for p in model.parameters()), micro_batch_size=MICRO,
               vocab=VOCAB, numeric_encoding="fixed 5 decimal places, integer K", max_positions=MAX_LENGTH,
               max_train_length=max(len(t) for g in groups for t,_ in g),
               targets_per_epoch=sum(len(t)-n for g in groups for t,n in g),
               tokens_per_epoch=sum(len(t) for g in groups for t,_ in g),
               loss="next-token cross entropy", torch=str(torch.__version__))
    assert cfg['max_train_length'] <= MAX_LENGTH
    with (output/'config.json').open('x') as f:
        json.dump(cfg, f, indent=2)
    print(json.dumps(cfg), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    start = perf_counter()
    step = 0
    with (output/'train.jsonl').open('x') as log:
        for epoch in range(1, cfg['epochs']+1):
            total = torch.zeros((), device=device)
            targets = 0
            for group in batches(groups, batch, cfg['seed'] + epoch):
                step += 1
                if step % 25 == 0:
                    check_memory(device)
                opt.param_groups[0]['lr'] = learning_rate(step, steps, cfg['warmup'], cfg['lr'])
                opt.zero_grad(set_to_none=True)
                count = sum(len(t)-n for t,n in group)
                for i in range(0, len(group), MICRO):
                    x, y = pack(group[i:i+MICRO], device)
                    logits, _ = model(x)
                    loss = F.cross_entropy(logits.flatten(0,1), y.flatten(), ignore_index=PAD, reduction='sum')
                    (loss/count).backward()
                    total += loss.detach()
                targets += count
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['clip'])
                opt.step()
                if step in (1, 20) or step % 100 == 0 or step % per == 0:
                    row = dict(epoch=epoch, step=step, steps=steps, targets=targets,
                               ce=total.item()/targets, seconds=perf_counter()-start,
                               mps_driver_gb=torch.mps.driver_allocated_memory()/1e9 if device == "mps" else None)
                    line = json.dumps(row, allow_nan=False)
                    print(line, file=log, flush=True)
                    print(line, flush=True)
            assert targets == cfg['targets_per_epoch']
            torch.save(dict(state=model.state_dict(), config=cfg, epoch=epoch),output/f'epoch-{epoch}.pt')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=("333k", "1m"))
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    args = parser.parse_args()
    train(args.size, args.device, Path(__file__).resolve().parents[1] / "work" / "discrete-5dp" / args.size)
