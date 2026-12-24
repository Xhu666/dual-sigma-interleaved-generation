"""Validation NLL for scheduling and autonomous decoding after training."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from .data import Batches, pack, validation_rows
from .joint_mixed import (EOS, MAX_POSITIONS, PAD, POINT, SCALAR, SYMBOLS, TOKEN_ID,
                          MixedDecoder, SplitSigmaDecoder)
from .scoring import score, summarize
from .solver import PREFIX
from .runtime import setup, check_memory


@torch.inference_mode()
def validation_nll(model, batches, device):
    """Average over target objects, including EOS, excluding prompts and padding."""
    model.eval()
    losses = []
    for tokens, values in batches.batches(16):
        check_memory(device)
        nll = model.teacher_forced(tokens.to(device), values.to(device))[0]
        losses.append(nll.cpu()[tokens[:, PREFIX:].ne(PAD)])
    return torch.cat(losses).mean().item()


@torch.inference_mode()
def teacher_forced(model, batches, scale, device):
    parts = []
    for tokens, values in batches.batches(16):
        check_memory(device)
        nll, masses, scalar, point = model.teacher_forced(tokens.to(device), values.to(device))
        valid = tokens[:, PREFIX:].ne(PAD)
        truth = values[:, PREFIX:]
        parts.append(tuple(x[valid] for x in (
            tokens[:, PREFIX:], masses.argmax(-1).cpu(), nll.cpu(),
            (scalar.cpu() - truth[..., 0]).abs() * scale,
            (point.cpu() - truth).norm(dim=-1) * scale,
            tokens[:, PREFIX-3:-3], tokens[:, PREFIX-2:-2], tokens[:, PREFIX-1:-1])))
    labels, top, nll, abs_error, distance, prev3, prev2, prev = (
        torch.cat(group) for group in zip(*parts))
    same = labels.eq(top)
    scalar = labels.eq(SCALAR)
    point = labels.eq(POINT)
    discrete = labels.lt(SCALAR)

    def counts(mask):
        return dict(correct=int(same[mask].sum()), targets=int(mask.sum()))

    def error(metric, mask):
        x = metric[mask]
        return dict(count=x.numel(), mean=float(x.mean()) if x.numel() else None)

    decisions = {}
    for op in ("REFLECT", "EXPAND", "CONTRACT_OUT", "CONTRACT_IN"):
        mask = prev3.eq(TOKEN_ID[op]) & discrete
        decisions[op] = counts(mask)
    return dict(targets=labels.numel(), joint_nll=float(nll.mean()),
                type_correct=int((same | (discrete & top.lt(SCALAR))).sum()),
                symbol=counts(discrete), scalar=counts(scalar), point=counts(point),
                scalar_mae=error(abs_error, scalar), point_mean_distance=error(distance, point),
                return_scalar_mae=error(abs_error, scalar & prev2.eq(TOKEN_ID["RETURN"])),
                return_point_distance=error(distance, point & prev.eq(TOKEN_ID["RETURN"])),
                reflect_point_distance=error(distance, point & prev.eq(TOKEN_ID["REFLECT"])),
                by_symbol={s: counts(labels.eq(TOKEN_ID[s])) for s in SYMBOLS[2:]},
                next_decision_after=decisions)


@torch.inference_mode()
def generate(model, prefixes, scale, device, *, generator=None):
    """Decode from the eight inputs only. Pass a torch.Generator for joint sampling."""
    ids, values = pack(prefixes, PREFIX, scale)
    query, cache = model(ids.to(device), values.to(device), use_cache=True)
    finished = torch.zeros(len(prefixes), dtype=torch.bool, device=device)
    generated, numbers = [], []
    for step in range(MAX_POSITIONS - PREFIX):
        masses, scalar, point, _, precision = model.joint_masses(query)
        if generator is None:
            ids = masses.argmax(-1)
        else:
            # Slot probabilities use the integrated masses. Only the selected
            # scalar or point is fed back, with its conditional value sigma.
            ids = torch.multinomial(masses[:, 0].softmax(-1), 1, generator=generator)
            noise = torch.randn(point.shape, device=point.device, dtype=point.dtype, generator=generator)
            residual = noise * precision.rsqrt().unsqueeze(-1)
            scalar = scalar + residual[..., 0]
            point = point + residual
        line = torch.stack((scalar, torch.zeros_like(scalar)), dim=-1)
        values = torch.where(ids.eq(POINT).unsqueeze(-1), point, line)
        values = values.masked_fill(ids.lt(SCALAR).unsqueeze(-1), 0.)
        generated.append(ids)
        numbers.append(values)
        finished |= ids[:, 0].eq(EOS)
        if step % 8 == 7 and finished.all().item():
            break
        query, cache = model(ids, values, cache, use_cache=True)
    traces = []
    for prefix, codes, xs in zip(prefixes, torch.cat(generated, 1).tolist(), torch.cat(numbers, 1).tolist()):
        seq = list(prefix)
        for code, (x, y) in zip(codes, xs):
            if code == POINT:
                seq.append([x * scale, y * scale])
            elif code == SCALAR:
                seq.append(x * scale)
            else:
                seq.append(SYMBOLS[code])
                if code == EOS:
                    break
        traces.append(seq)
    return traces


def evaluate(model, config, epoch, rows, output, device, *, sample_seed=None, split="validation"):
    model.eval()
    scale = config["scale"]
    batch_size = config["micro_batch_size"]
    generator = None if sample_seed is None else torch.Generator(device=device).manual_seed(sample_seed)
    output.mkdir(parents=True, exist_ok=False)
    teacher = teacher_forced(model, Batches(rows, scale), scale, device)
    results = []
    started = perf_counter()
    with (output / "predictions.jsonl").open("x", encoding="utf-8") as out:
        for start in range(0, len(rows), batch_size):
            check_memory(device)
            group = rows[start:start + batch_size]
            traces = generate(model, [row[:PREFIX] for row in group], scale, device, generator=generator)
            for seq, reference in zip(traces, group):
                record = score(seq, reference)
                results.append(record)
                print(json.dumps(record, allow_nan=False), file=out)
            if len(results) % 640 == 0 or len(results) == len(rows):
                print(f"free generation {len(results)}/{len(rows)}", flush=True)
    seconds = perf_counter() - started
    free = dict(seconds=seconds, **summarize(results))
    metrics = dict(split=split, validation=f"short-{split}.jsonl", epoch=epoch, device=device,
                   decoding="greedy" if generator is None else "sample", sample_seed=sample_seed,
                   batch_size=batch_size, torch_version=str(torch.__version__),
                   teacher_forced=teacher, max_positions=MAX_POSITIONS, free=free)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n",
                                          encoding="utf-8")
    n = free["samples"]
    print(f"{split} NLL {teacher['joint_nll']:.6f} | "
          f"answer {free['thresholds']['0.1']['both'] / n:.2%} | joint {free['joint'] / n:.2%}",
          flush=True)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda")
    parser.add_argument("--sample-seed", type=int, help="Sample objects and values with this seed (default: greedy).")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    args = parser.parse_args()
    setup(args.device)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = saved["config"]
    decoder = SplitSigmaDecoder if "value_log_sigma" in saved["state"] else MixedDecoder
    model = decoder(**{k: config[k] for k in ("width", "ff_width", "layers", "heads")})
    model.load_state_dict(saved["state"])
    path = Path(__file__).resolve().parents[1] / "data" / f"short-{args.split}.jsonl"
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line)["sequence"] for line in handle]
    evaluate(model.to(args.device), config, saved["epoch"], rows, args.output, args.device,
             sample_seed=args.sample_seed, split=args.split)
