"""Score the all-token simplex decoder under the same object-level replay rules."""

from collections import defaultdict
import json
from pathlib import Path
import argparse
from time import perf_counter

import torch

from .runtime import setup, check_memory
from .scoring import score, summarize
from .simplex_discrete import Decoder, MAX_LENGTH, SYMBOLS, EOS, PAD, IDS, VOCAB, encode, decode, pack
from .solver import PREFIX


@torch.inference_mode()
def teacher_forced(model, examples, device):
    counts = torch.zeros((3, 2), dtype=torch.long, device=device)
    examples = sorted(examples, key=lambda p: len(p[0]))
    for i in range(0, len(examples), 16):
        x, y = pack(examples[i:i+16], device)
        correct = model(x)[0].argmax(-1).eq(y)
        masks = (y.ne(PAD), (y >= 2) & (y < len(SYMBOLS)), (y >= IDS["0"]) & (y <= IDS["9"]))
        for j, mask in enumerate(masks):
            counts[j, 0] += (mask & correct).sum()
            counts[j, 1] += mask.sum()
    return {key: dict(correct=a, targets=b, accuracy=a/b)
            for key, (a,b) in zip(('all', 'symbol', 'digits'), counts.tolist())}


@torch.inference_mode()
def generate(model, prefixes, device):
    # Batches share input length only. No reference target or grammar enters decoding.
    tokens = torch.tensor(prefixes, device=device)
    logits, cache = model(tokens, use_cache=True)
    finished = torch.zeros(len(prefixes), dtype=torch.bool, device=device)
    suffix = []
    for step in range(MAX_LENGTH - tokens.size(1)):
        token = logits[:, 0].argmax(-1)
        suffix.append(token)
        finished |= token.eq(EOS)
        if step % 16 == 15 and finished.all().item():
            break
        logits, cache = model(token[:, None], cache, use_cache=True)
    return [s[:s.index(EOS)+1] if EOS in s else s for s in torch.stack(suffix, dim=1).tolist()]


def evaluate(checkpoint, output, device, split):
    setup(device)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert tuple(saved['config']['vocab']) == VOCAB
    model = Decoder(saved['config']['width'], saved['config']['ff_width'])
    model.load_state_dict(saved['state'])
    model = model.to(device).eval()
    data = Path(__file__).resolve().parents[1] / "data" / f"short-{split}.jsonl"
    with data.open(encoding="utf-8") as stream:
        rows = [json.loads(line)["sequence"] for line in stream]
    encoded = [encode(r) for r in rows]
    inputs = defaultdict(list)
    for i, (r,(tokens,start)) in enumerate(zip(rows,encoded)):
        prefix, n = encode(r[:PREFIX])
        assert n == start and prefix == tokens[:start]
        inputs[n].append((i,prefix))
    teacher = teacher_forced(model, encoded, device)
    print(json.dumps(teacher), flush=True)
    output.mkdir(parents=True, exist_ok=False)
    results = [None]*len(rows)
    start = perf_counter()
    done = 0
    batch = 64
    for group in inputs.values():
        for offset in range(0, len(group), batch):
            check_memory(device)
            chunk = group[offset:offset+batch]
            prefixes = [p for _,p in chunk]
            # Repeat an input in the last batch to keep the MPS cache batch dimension fixed.
            prefixes += [prefixes[-1]] * (batch-len(prefixes))
            for (idx,p), suffix in zip(chunk,generate(model,prefixes,device)):
                trace = rows[idx][:PREFIX]+decode(suffix)
                result = score(trace,rows[idx])
                result.update(output_ids=suffix, prefix_tokens=len(p))
                results[idx] = result
            done += len(chunk)
            print(f'generated {done}/{len(rows)}', flush=True)
    with (output/'predictions.jsonl').open('x') as f:
        for r in results:
            print(json.dumps(r,allow_nan=False),file=f)
    seconds = perf_counter()-start
    metrics = dict(split=split, device=device, decoding='greedy', epoch=saved['epoch'], teacher_forced=teacher, max_total_tokens=MAX_LENGTH,
                   mean_reference_tokens=sum(len(t) for t,n in encoded)/len(rows),
                   mean_reference_objects=sum(map(len,rows))/len(rows),
                   mean_generated_tokens=sum(len(r['output_ids']) for r in results)/len(rows),
                   free=dict(seconds=seconds, **summarize(results)))
    (output/'metrics.json').write_text(json.dumps(metrics,indent=2,allow_nan=False)+'\n')
    print(json.dumps(metrics), flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default="cpu")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.output, args.device, args.split)
