from pathlib import Path
import numpy as np
from .qm9_ablation import pack

DATA = Path(__file__).resolve().parents[1] / "data/prepared.json"


def scales(rows):
    # One scalar per physical quantity. All three spatial axes share one scale.
    alpha = np.asarray([row[1] for row in rows])
    xyz = np.concatenate([row[3] for row in rows])
    return float(np.sqrt(np.mean(alpha**2))), float(np.sqrt(np.mean(xyz**2)))


def prepare(rows, vocab, alpha_rms, xyz_rms, *, layout="interleaved"):
    records = pack(rows, vocab, layout)
    for _, values, _, coords in records:
        values[2] = [v / alpha_rms for v in values[2]]
        for j in coords:
            values[j] = [v / xyz_rms for v in values[j]]
    return records
