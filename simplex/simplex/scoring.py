"""Validation metrics for autonomous Nelder–Mead traces, in original units."""

import math
from collections import Counter
from statistics import mean, median

from .checker import TraceError, check_trace
from .solver import PREFIX, objective

TOL = .1
NUM, XY = "scalar", "point"


def kind(x):
    if isinstance(x, str):
        return x
    if isinstance(x, list):
        return XY if len(x) == 2 and all(math.isfinite(y) for y in x) else "invalid"
    return NUM if math.isfinite(x) else "invalid"


def parseable(layout):
    """Check the output grammar only, without consulting a target or enforcing decisions."""
    if layout[:3] != [NUM] * 3:
        return False
    pos = 3
    while layout[pos:pos + 3] == ["REFLECT", XY, NUM]:
        pos += 3
        if layout[pos:pos + 1] == ["ACCEPT_REFLECT"]:
            pos += 1
        elif layout[pos:pos + 3] == ["EXPAND", XY, NUM]:
            if layout[pos + 3:pos + 4] not in (["ACCEPT_EXPAND"], ["ACCEPT_REFLECT"]):
                return False
            pos += 4
        elif layout[pos:pos + 3] in (["CONTRACT_IN", XY, NUM], ["CONTRACT_OUT", XY, NUM]):
            pos += 3
            if layout[pos:pos + 1] == ["ACCEPT_CONTRACT"]:
                pos += 1
            elif layout[pos:pos + 5] == ["SHRINK", XY, NUM, XY, NUM]:
                pos += 5
            else:
                return False
        else:
            return False
    return layout[pos:] == ["RETURN", XY, NUM, "<EOS>"]


def score(trace, reference):
    got = list(map(kind, trace[PREFIX:]))
    target = list(map(kind, reference[PREFIX:]))
    parsed = parseable(got)
    first = next((i for i, (g, t) in enumerate(zip(got, target)) if g != t), None)
    if first is None and len(got) != len(target):
        first = min(len(got), len(target))
    result = dict(sequence=trace, parseable=parsed, matched=got == target,
                  eos=got[-1:] == ["<EOS>"], updates=got.count("REFLECT"),
                  reference_updates=target.count("REFLECT"), reference_point=reference[-3],
                  reference_value=reference[-2], first_layout_error=None,
                  replay_error=None, point_error=None, value_error=None, self_error=None,
                  objective_at_prediction=None, converged=False)
    if first is not None:
        result["first_layout_error"] = dict(position=PREFIX + first,
            expected=target[first] if first < len(target) else "end",
            actual=got[first] if first < len(got) else "end")
    try:
        check_trace(trace, atol=TOL)
    except TraceError as error:
        result["replay_error"] = dict(position=error.position, reason=str(error))
    if parsed:
        f = objective(trace[1], trace[2], trace[-3])
        result.update(point_error=math.dist(trace[-3], reference[-3]),
                      value_error=abs(trace[-2] - reference[-2]),
                      self_error=abs(trace[-2] - f), objective_at_prediction=f, converged=f <= trace[6])
    result["legal"] = result["matched"] and result["replay_error"] is None
    result["joint"] = result["legal"] and result["point_error"] < TOL and result["value_error"] < TOL
    return result


def summarize(results):
    n = len(results)
    parsed = [row for row in results if row["parseable"]]
    metrics = dict(samples=n, tolerance=TOL)
    for field in ("parseable", "eos", "matched", "legal", "joint", "converged"):
        metrics[field] = sum(row[field] for row in results)
    metrics["replay_pass"] = sum(row["replay_error"] is None for row in results)
    metrics["mean_updates"] = mean(r["updates"] for r in results)
    metrics["reference_mean_updates"] = mean(r["reference_updates"] for r in results)
    metrics["first_layout_errors"] = Counter(
        e["expected"] + " -> " + e["actual"] for row in results if (e := row["first_layout_error"]))
    metrics["first_replay_error_positions"] = Counter(
        e["position"] for row in results if (e := row["replay_error"]))
    for key in ("point_error", "value_error", "self_error"):
        errors = sorted(r[key] for r in parsed)
        metrics[key] = dict(count=len(errors), mean=mean(errors) if errors else None,
                            median=median(errors) if errors else None,
                            p90=errors[math.ceil(.9 * len(errors)) - 1] if errors else None)
    metrics["thresholds"] = {
        str(t): dict(point=sum(r["point_error"] < t for r in parsed),
                     value=sum(r["value_error"] < t for r in parsed),
                     both=sum(max(r["point_error"], r["value_error"]) < t for r in parsed),
                     matched_point=sum(r["matched"] and r["point_error"] < t for r in parsed))
        for t in (1., .1, .01)}
    return metrics
