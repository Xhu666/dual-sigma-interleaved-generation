"""Validation-only scaling analysis. Read existing predictions and do not train."""
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
root = here.parent
base = root / 'runs'
sys.path.insert(0, str(root))
from simplex.scoring import score
from simplex.solver import PREFIX

def read(p):
    return json.loads(p.read_text(encoding="utf-8"))

def lines(p):
    with p.open(encoding="utf-8") as f:
        for row in f:
            yield json.loads(row)["sequence"]

def write(p, rows):
    target = root / "work" / "scaling"
    target.mkdir(exist_ok=True, parents=True)
    with (target / p).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def measure(folder, refs, three):
    run = base / folder
    config = read(run / "config.json")
    metrics = read(run / "validation/metrics.json")
    with (run / "epochs.csv").open(newline="", encoding="utf-8-sig") as f:
        epochs = list(csv.DictReader(f))
    best = min(epochs, key=lambda r: float(r["val_nll"]))
    assert config["training_seed"] == 43 and config["validation_seed"] == 44
    assert config["split_sigma"] and config["sampling"]["budget"] == [1, 3]
    assert metrics["validation"] == "short-validation.jsonl" and int(best["epoch"]) == metrics["epoch"]
    assert abs(float(best["val_nll"]) - metrics["teacher_forced"]["joint_nll"]) < 1e-5
    flags = []
    for seq, ref in zip(lines(run / "validation/predictions.jsonl"), refs, strict=True):
        assert seq[:PREFIX] == ref[:PREFIX]
        r = score(seq, ref)
        error = max(r["point_error"], r["value_error"]) if r["parseable"] else math.inf
        flags.append((r["joint"], error < .1, error < .01))
    joint, answer, strict = np.asarray(flags, dtype=int).T
    assert metrics["free"]["joint"] == joint.sum()
    assert metrics["free"]["thresholds"]["0.1"]["both"] == answer.sum()
    row = dict(size=config["size"], parameters=config["parameters"], epoch=metrics["epoch"],
               stop=len(epochs), min_lr=config["plateau"]["min_lr"], patience=config["early_stop"]["patience"],
               nll=metrics["teacher_forced"]["joint_nll"], joint=joint.mean(), answer=answer.mean(),
               strict=strict.mean(), three=joint[three].mean(), joint_count=joint.sum(),
               answer_count=answer.sum(), three_count=joint[three].sum(), n=len(refs), n_three=three.sum())
    return row, dict(joint=joint, answer=answer, strict=strict, three=joint[three])

def extrapolate(ns, y):
    # Pass the three points through y(N) = limit - A*(N/N_1M)**(-alpha).
    # Fit the signed metric itself, including NLL, without taking log(NLL).
    x = np.log(ns / ns[1])
    ratio = (y[2] - y[1]) / (y[1] - y[0])
    assert 0 < ratio < -x[2] / x[0]
    lo, hi = 0., 30.
    for _ in range(80):
        alpha = (lo + hi) / 2
        if -math.expm1(-alpha*x[2]) / math.expm1(-alpha*x[0]) > ratio:
            lo = alpha
        else:
            hi = alpha
    A = (y[2] - y[1]) / (1 - math.exp(-alpha*x[2]))
    limit = y[1] + A
    curve = limit - A * np.exp(-alpha*x)
    assert np.allclose(curve[:3], y)
    linear = y[2] + (y[2]-y[1])*(x[3]-x[2])/x[2]
    return dict(ten_m_params=int(ns[3]), limit=limit, A=A, alpha=alpha,
                diminishing=curve[3], recent_slope=linear)

def main():
    refs = list(lines(root / "data/short-validation.jsonl"))
    three = np.array([q.count("REFLECT") == 3 for q in refs])
    assert len(refs) == 5000 and three.sum() == 1521
    runs = ["333k", "1m", "3.16m"]
    points, obs = zip(*(measure(run, refs, three) for run in runs))
    assert [p["epoch"] for p in points] == [29, 41, 38]
    ten = read(root / "control-3epochs/10m/config.json")["parameters"]
    ns = np.array([p["parameters"] for p in points] + [ten])
    forecasts = [dict(metric=k, **extrapolate(ns, [p[k] for p in points]))
                 for k in ("joint", "answer", "three", "nll")]
    paired = []
    rng = np.random.default_rng(20261219)
    for i in (1, 2):
        for k in obs[i]:
            d = obs[i][k] - obs[i-1][k]
            counts = np.bincount(d+1, minlength=3)
            draws = rng.multinomial(len(d), counts/len(d), size=20000)
            low, high = np.quantile(100*(draws[:, 2]-draws[:, 0])/len(d), [.025, .975])
            paired.append(dict(smaller=points[i-1]["size"], larger=points[i]["size"],
                               metric=k, n=len(d), lost=counts[0], gained=counts[2],
                               delta_pp=100*d.mean(), low_pp=low, high_pp=high))
    write("measured.csv", points)
    write("paired.csv", paired)
    write("scenarios.csv", forecasts)

if __name__ == "__main__":
    main()
