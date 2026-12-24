"""Generate the short-budget training set and read the fixed validation split."""

import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .checker import check_trace
from .joint_mixed import POINT, SCALAR, TOKEN_ID
from .solver import solve

SAMPLING = dict(a=(-1, 1), b=(0.5, 8), radius=1, epsilon=(0.005, 0.05), budget=(1, 3))
VALIDATION = Path(__file__).resolve().parents[1] / "data" / "short-validation.jsonl"


def triangle(rng, radius):
    while True:
        pts = [[rng.uniform(-radius, radius) for _ in range(2)] for _ in range(3)]
        (x, y), (u, v), (s, t) = pts
        if (u - x) * (t - y) != (s - x) * (v - y):
            return pts


def sample(rng, *, a, b, radius, epsilon, budget):
    def log_uniform(lo, hi):
        return math.exp(rng.uniform(math.log(lo), math.log(hi)))

    center = rng.uniform(*a)
    weight = log_uniform(*b)
    points = triangle(rng, radius)
    tolerance = log_uniform(*epsilon)
    lo, hi = budget
    # Preserve the original seeded draw order for the 1-3 step budget.
    steps = lo + int(rng.random() * (hi - lo + 1))
    return ["<BOS>", center, weight, *points, tolerance, steps]


def training_rows(n, seed):
    rng = random.Random(seed)
    for _ in range(n):
        sequence = solve(sample(rng, **SAMPLING))
        check_trace(sequence)
        yield sequence


def validation_rows():
    with VALIDATION.open(encoding="utf-8") as stream:
        return [json.loads(line)["sequence"] for line in stream]


def shared_scale(rows):
    total, count = 0., 0
    for row in rows:
        for obj in row:
            if isinstance(obj, str):
                continue
            if isinstance(obj, list):
                x, y = obj
                total += x * x + y * y
                count += 2
            else:
                total += obj * obj
                count += 1
    return math.sqrt(total / count)


def pack(rows, length, scale):
    ids = np.zeros((len(rows), length), dtype=np.int64)
    values = np.zeros((len(rows), length, 2), dtype=np.float32)
    for i, row in enumerate(rows):
        for j, obj in enumerate(row):
            if isinstance(obj, str):
                ids[i, j] = TOKEN_ID[obj]
            elif isinstance(obj, list):
                ids[i, j] = POINT
                values[i, j] = obj[0] / scale, obj[1] / scale
            else:
                ids[i, j] = SCALAR
                values[i, j, 0] = obj / scale
    return torch.from_numpy(ids), torch.from_numpy(values)


class Batches:
    def __init__(self, rows, scale):
        grouped = defaultdict(list)
        for row in rows:
            grouped[16 * math.ceil(len(row) / 16)].append(row)
        self.groups = [pack(group, length, scale) for length, group in sorted(grouped.items())]

    def batches(self, batch_size, seed=None):
        rng = random.Random(seed)
        batches = []
        for group in self.groups:
            indices = list(range(len(group[0])))
            if seed is not None:
                rng.shuffle(indices)
            batches.extend((group, indices[i:i + batch_size]) for i in range(0, len(indices), batch_size))
        if seed is not None:
            rng.shuffle(batches)
        for group, indices in batches:
            yield tuple(t[indices] for t in group)
