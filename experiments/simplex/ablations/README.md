**English** · [简体中文](README.zh-CN.md)　|　[UniSigma](../../../README.md)

# Dual-σ ablation and paired evaluation

[Theory](../../../docs/theory.md) · [Reproduction guide](../../../REPRODUCE.md) · [Research report](../../../paper/report.pdf)

This directory incorporates [xxzzmmsasr/dual-sigma-simplex at 167fb43](https://github.com/xxzzmmsasr/dual-sigma-simplex/tree/167fb43fdc49c57c70498621a5d9a1fce0b9e736). The experiments use code, data and epoch-three weights from [397a556](https://github.com/Xhu666/UniSigma/tree/397a556db8a7febe79e03d2b9d8937873bc4d061). Everything needed is in [simplex](../). See [contributions and evidence](ai_usage.md).

## The shared-scale constraint

The [derivation](../../../docs/theory.md) shows how slot and value gradients can cancel. Pages 8–13 extend the example to ten symbols, one scalar and one 2D point. At fixed query and geometry, splitting scales reduces the optimal single-step NLL from 2.609907 to 1.798085 in this example.

| Question | Finding | Evidence |
| --- | --- | --- |
| Does the analytic solution match the decoder? | At the shared optimum, gradients are −0.75 and +0.75. The optimal loss gap is 0.811821 nat. | [Independent calculation](src/affine_decoder.py) · [Decoder](src/counterexample.py) · [Results](results/counterexample.json) |
| Does copying the shared head recover the distribution? | Maximum absolute differences in probabilities, means, scales and losses were zero over 97,804 valid targets. | [Script](src/verify.py) · [Checks](results/checks.json) |
| What if we double only the value scale? | Likelihood changes. All 5,000 greedy trace pairs remain identical because the decoder writes the conditional mean. | [Protocol](protocol.md) · [Checks](results/checks.json) |
| How common is cancellation? | Of 60,622 numeric targets, 6,130 had opposite signs and 224 had at least 50% cancellation. This local diagnostic cannot explain the overall gain by itself. | [Gradients](results/checks.json) |

## 1M models after three epochs

[Table](results/summary_abc.csv) · [Dictionary](results/) · [Configuration](configs/experiments.json) · [Paired intervals](results/paired_abc.csv) · [Steps](results/steps_abc.csv) · [Branches](results/branches_abc.csv)

Each group used training seed 46 and 4,695 updates. Greedy CPU decoding started with the same eight objects. All [5,000 test cases](../data/short-test.jsonl) count, including failures. Joint success requires a correct answer and valid trace.

| Group | Parse rate | Answer accuracy | Valid trace | Joint success |
|---|---:|---:|---:|---:|
| [A Shared σ](outputs/A/predictions.jsonl) | 94.74% | 27.18% | 3.20% | 142 (2.84%) |
| [B Discrete, five decimals](outputs/B/predictions.jsonl) | 99.84% | 2.20% | 0.00% | 0 (0.00%) |
| [C Dual σ](outputs/C/predictions.jsonl) | 99.96% | 30.02% | 4.84% | 205 (4.10%) |

A and C differ only in scale sharing. C alone passed 147 cases and A alone passed 84. One-update cases contributed 62 of the net 63. The difference was 1.26 percentage points, [paired 95% interval](results/paired.json) [0.66, 1.86]. Each configuration used one seed. Intervals reflect problem sampling only. These cases had been used for post-selection review. B also changes representation, length and network configuration, supporting a system-level comparison.

[Three-epoch validation](../baselines/) and [early stopping](../runs/) have separate records. The 3.16M model reached 62.18% at epoch 38. That figure cannot isolate the effect of separating scales.

## Reproduction

Run from the repository root with Python 3.11 or newer. These standard-library commands independently replay 15,000 sequences and check the twelve-candidate example.

```sh
python -B experiments/simplex/ablations/src/offline.py
python -B experiments/simplex/ablations/src/affine_decoder.py
```

After [environment setup](../README.md), check the example with the project decoder and rescore seven CSV tables. The scripts reuse archived predictions and timings. Choose a new directory.

```sh
python -B experiments/simplex/ablations/src/counterexample.py --root experiments/simplex
python -B experiments/simplex/ablations/src/recheck.py --root . --out work/ablation-rescore
```

To regenerate, first run A, C and the mechanism checks, then add B in the same directory. The second command reuses B if present.

```sh
python -B experiments/simplex/ablations/src/reproduce.py --root . --out work/ablation-rerun
python -B experiments/simplex/ablations/src/compare_abc.py --root . --ac work/ablation-rerun --out work/ablation-rerun
```
