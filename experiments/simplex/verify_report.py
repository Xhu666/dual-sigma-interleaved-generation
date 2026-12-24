"""Rebuild the short-budget training set and rescore the archived outputs. No training."""
import json
from collections import Counter
from pathlib import Path

from simplex.checker import TraceError, check_trace
from simplex.data import training_rows
from simplex.scoring import score, summarize
from simplex.solver import PREFIX, solve

here = Path(__file__).resolve().parent
with (here / "trace-statistics.json").open(encoding="utf-8") as f:
    record = json.load(f)
example = solve(record["sample"][:PREFIX])
assert example == record["sample"]
check_trace(example)
for i, obj in ((12, [1, 0]), (13, 2), (14, "ACCEPT_REFLECT"), (17, "ACCEPT_REFLECT"),
               (23, [0, 0]), (25, "REFLECT")):
    try:
        check_trace(example[:i] + [obj] + example[i + 1:], atol=.1)
    except TraceError as err:
        assert err.position == i
    else:
        raise AssertionError(f"Undetected error at {i}")
print("Table 3: reference replay and 6 injected errors passed.")

seen = set()
for name, seed, n, source in (("train", 43, 100000, "short-train.jsonl"),
                              ("validation", 44, 5000, "short-validation.jsonl"),
                              ("test", 20261219, 5000, "short-test.jsonl")):
    counts, depths = Counter(), Counter()
    if source:
        with (here / "data" / source).open(encoding="utf-8") as f:
            refs = [json.loads(row)["sequence"] for row in f]
        assert len(refs) == n
    for i, seq in enumerate(training_rows(n, seed)):
        if source:
            assert seq[:PREFIX] == refs[i][:PREFIX]
            check_trace(refs[i])
        seen.add((seq[1], seq[2]))
        counts.update(x for x in seq if isinstance(x, str))
        depths[seq.count("REFLECT")] += 1
    print(name, "instances", n, "depth", sorted(depths.items()), "symbols", dict(counts))
    if name == "train":
        continue
    for size in ("333k", "1m", "3.16m"):
        print(size)
        with (here / "runs" / size / name / "predictions.jsonl").open(encoding="utf-8") as f:
            outputs = [json.loads(row)["sequence"] for row in f]
        assert len(outputs) == n
        assert all(a[:PREFIX] == b[:PREFIX] for a, b in zip(outputs, refs))
        scored = [score(y, ref) for y, ref in zip(outputs, refs)]
        results = summarize(scored)
        answer = results["thresholds"]["0.1"]["both"]
        print(name, "parsed/answer/legal/joint", results["parseable"], answer, results["legal"], results["joint"])
        print("Mean return errors", results["point_error"]["mean"], results["value_error"]["mean"])
        def types(seq):
            return tuple("D" if isinstance(x, str) else "P" if isinstance(x, list) else "S" for x in seq[PREFIX:])
        print("Length/type/symbol matches", sum(len(y) == len(ref) for y, ref in zip(outputs, refs)),
              sum(types(y) == types(ref) for y, ref in zip(outputs, refs)), results["matched"])
        print("Joint successes by depth", [sum(y["joint"] for y in scored if y["reference_updates"] == j)
                                          for j in range(4)])
        for branch in ("EXPAND", "CONTRACT_IN", "CONTRACT_OUT", "SHRINK"):
            group = [y for y, ref in zip(scored, refs) if branch in ref]
            print(branch, sum(y["joint"] for y in group), "/", len(group))
        if name == "test" and size == "3.16m":
            print("First error in case 439:", scored[438]["replay_error"])
assert len(seen) == 110000
print("Distinct (a,b) pairs:", len(seen))
