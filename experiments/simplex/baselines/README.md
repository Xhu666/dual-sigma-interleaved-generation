**English** · [简体中文](README.zh-CN.md)　|　[UniSigma](../../../README.md)

# Matched-budget simplex baselines

All eight models used the same problems with an update budget K of 1, 2 or 3. At 333K and 1M all three groups are available. The [1M test](../ablations/) compares them on identical problems. At 10M only groups A and C are available.

[Results and timings](report.md) · [Counts](results.csv) · [Paired statistics](comparison.json) · [Shared σ](shared/) · [First errors](sigma/) · [Theory](../../../docs/theory.md)

## Checkpoints and splits

| Group | 333K | 1M | 10M | Code |
|---|---|---|---|---|
| A Shared σ | [Epoch 3](shared/333k/last.pt) | [Epoch 3](shared/1m/last.pt) | [Epoch 3](shared/10m/last.pt) | [MixedDecoder](../simplex/joint_mixed.py#L19) · [Training](../train_fixed.py) · [Evaluation](../simplex/evaluate.py) |
| B Discrete, five decimals | [Epoch 3](discrete-5dp/333k/epoch-3.pt) | [Epoch 3](discrete-5dp/1m/epoch-3.pt) | — | [Encoding and training](../simplex/simplex_discrete.py) · [Evaluation](../simplex/evaluate_discrete.py) |
| C Dual σ | [Epoch 3](../control-3epochs/333k/last.pt) | [Epoch 3](../control-3epochs/1m/last.pt) | [Epoch 3](../control-3epochs/10m/last.pt) | [SplitSigmaDecoder](../simplex/joint_mixed.py#L72) · [Training](../train_fixed.py) · [Evaluation](../simplex/evaluate.py) |

Each checkpoint directory contains `config.json`, `train.jsonl`, `validation/metrics.json` and `validation/predictions.jsonl` in validation order. Group A stores epoch three as last.pt. B also includes the first two epochs, runtime and memory logs, [333K rounding checks](discrete-5dp/333k/precision.json) and first-decision analyses for [333K](discrete-5dp/333k/report.md) and [1M](discrete-5dp/1m/report.md). Older records call group A mixed, shared or joint affine.

| Purpose | Cases | Seed | Contents |
| --- | ---: | ---: | --- |
| [Training](../data/short-train.jsonl) | 100,000 | 43 | Same case order, full precision, independent uniform K |
| [Validation](../data/short-validation.jsonl) | 5,000 | 44 | Figures, predictions and table below |
| [Test](../data/short-test.jsonl) | 5,000 | 20261219 | Original review cases, [1M table](../ablations/results/summary_abc.csv) and [predictions](../ablations/outputs/) |

K caps simplex updates per problem. With early termination, actual update counts of 0, 1, 2 and 3 occurred in [164, 1,731, 1,584 and 1,521 validation cases](short-validation-summary.json). Every model trained for three epochs with 1,565 optimizer steps per epoch. See [splits](../data/splits.json).

## Greedy validation after epoch three

| Group | Parameters | Parsed | Answer | Valid trace | Joint | Train (s) | Generate and score (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| [A · 333K](shared/333k/) | 333,871 | 96.08% | 8.52% | 0.68% | 0.46% | 84.69 | 4.90 |
| [B · 333K](discrete-5dp/333k/) | 333,589 | 99.94% | 1.96% | 0.00% | 0.00% | 755.75 | 28.13 |
| [C · 333K](../control-3epochs/333k/) | 333,968 | 99.84% | 7.98% | 0.26% | 0.22% | 82.82 | 4.59 |
| [A · 1M](shared/1m/) | 999,896 | 93.86% | 26.34% | 3.30% | 2.82% | 141.91 | 4.91 |
| [B · 1M](discrete-5dp/1m/) | 999,743 | 99.76% | 1.88% | 0.00% | 0.00% | 1,113.17 | 61.83 |
| [C · 1M](../control-3epochs/1m/) | 1,000,057 | 100.00% | 30.48% | 5.26% | 4.26% | 117.52 | 5.08 |

![Validation results at 333K and 1M](scaling.png)

All models receive eight objects. B formats floats to five decimal places and keeps K as an integer. Each operation is one token. We reconstruct objects from the output characters and use the [same scorer](../simplex/scoring.py) and full-precision answers. A correct answer requires a parse and point and value errors below 0.1. Trace validity checks actions, types, termination and numerical replay. Joint success requires both. Failed parses remain in the denominator. See `first_layout_error` and `replay_error`.

In `metrics.json`, `free` stores autonomous results. `thresholds["0.1"].both`, `legal` and `joint` count answers, valid traces and joint successes. See count and mean under point_error and value_error. Teacher forcing diagnoses individual steps. B measures cross-entropy per token, while A and C measure joint NLL per object. Compare common task metrics across groups.

**Training conditions.** Seed 46, effective batch 64, AdamW, 100 warmup steps to 0.0003, cosine decay to 0.00003, Apple M5, PyTorch 2.13.0, MPS FP32. Training time ends at step 4,695. Evaluation includes decoding, replay, scoring and writing. B changes sequence length, encoding, readout and feed-forward width. A and C share a backbone at each size. C adds a scale readout. Each group used one seed.

## Generate from weights

Follow the [setup](../README.md). From `experiments/simplex/`, generate the 1M predictions in new directories.

```bash
python -m simplex.evaluate baselines/shared/1m/last.pt --split test --device mps --output work/test-1m-A
python -m simplex.evaluate_discrete baselines/discrete-5dp/1m/epoch-3.pt --split test --device mps --output work/test-1m-B
python -m simplex.evaluate control-3epochs/1m/last.pt --split test --device mps --output work/test-1m-C
```

Replace 1m with 333k, or use cpu or cuda. For validation use `--split validation` and a fresh destination. Keep the device, split and timing scope fixed across groups. [Early-stopped models](../runs/) use a different training and selection policy.

## Rebuild statistics or retrain

Write results to `work/baselines/`. The first module compares six runs. The sigma modules also include 10M.

```bash
python -m baselines.compare
python -m baselines.shared.analyze
python -m baselines.sigma.analyze
python -m baselines.sigma.prefix
python -m baselines.sigma.iterations
```

Optional plot modules are `baselines.plot`, `baselines.shared.plot`, `baselines.sigma.plot` and `baselines.sigma.prefix_plot`. Run each with `python -m` after the statistics scripts. They require rsvg-convert. Original plots are included.

For fresh 1M runs, A and C evaluate automatically. B saves every epoch and uses a separate evaluator.

```bash
python train_fixed.py 1m --shared --device mps
python -m simplex.simplex_discrete 1m --device mps
python train_fixed.py 1m --device mps
python -m simplex.evaluate_discrete work/discrete-5dp/1m/epoch-3.pt --split validation --device mps --output work/discrete-5dp/1m/validation
```

The archive uses original weights and records. Local paths were normalized, A and C share a training loop and evaluation accepts device and split arguments. B regenerates training cases with the original seed. A and C read the same cases from disk.
