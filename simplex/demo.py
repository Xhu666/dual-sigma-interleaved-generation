"""Decode the eight inputs of table 7, or supply a JSON array as the first argument."""
import json
import sys
from pathlib import Path

import torch

from simplex.evaluate import generate
from simplex.joint_mixed import SplitSigmaDecoder
from simplex.runtime import setup
from simplex.scoring import score
from simplex.solver import PREFIX, solve


here = Path(__file__).resolve().parent
setup("cpu")
if len(sys.argv) > 1:
    prefix = json.loads(sys.argv[1])
else:
    with (here / "data/short-test.jsonl").open(encoding="utf-8") as rows:
        prefix = json.loads(next(row for i, row in enumerate(rows, 1) if i == 45))["sequence"][:PREFIX]
saved = torch.load(here / "runs/3.16m/best.pt", map_location="cpu", weights_only=True)
cfg = saved["config"]
model = SplitSigmaDecoder(**{key: cfg[key] for key in ("width", "ff_width", "layers", "heads")})
model.load_state_dict(saved["state"])
model.eval()
trace = generate(model, [prefix], cfg["scale"], "cpu")[0]
# The reference is used for scoring only after generation has ended.
print(json.dumps(score(trace, solve(prefix)), indent=2, ensure_ascii=False))
