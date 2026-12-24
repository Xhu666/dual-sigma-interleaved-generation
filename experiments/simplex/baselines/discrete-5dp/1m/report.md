**English** · [简体中文](report.zh-CN.md)　|　[UniSigma](../../../../../README.md)

# Does scaling improve whole-problem accuracy?

On the same 5,000 validation cases, scaling from 333K to 1M gave the joint affine model 891 additional correct answers. The character model lost four. The accuracy gap grew from 6.56 to 24.46 percentage points. The paired difference in gains was **17.90 points**, 95% bootstrap interval [16.48, 19.30].

![Paired accuracy and joint success from 333K to 1M](paired-scaling.png)

[PDF](paired-scaling.pdf) · [SVG](paired-scaling.svg) · [Four runs](scaling.json) · [1M comparison](comparison.json) · [Protocol](protocol.md)

## Results

All models used budgets 1–3, the same 100,000 training cases, three epochs, 4,695 updates, three layers and four heads. At 1M the discrete model has 999,743 parameters and the affine model 999,896. The discrete model uses five-decimal strings for input and output. Only the 1M discrete run was new. We reused epoch-three predictions for the others. Main metrics use greedy prompt-only generation with all failures included.

| Metric | Discrete 333K | Discrete 1M | Joint affine 333K | Joint affine 1M |
|---|---:|---:|---:|---:|
| Parsed | 99.94% | 99.76% | 96.08% | 93.86% |
| All initial values pass | 0.10% | 0.12% | 69.70% | 76.10% |
| Actions, types and termination | 3.86% | 7.12% | 23.54% | 21.56% |
| Answer | 1.96% | 1.88% | 8.52% | 26.34% |
| Valid trace | 0% | 0% | 0.68% | 3.30% |
| Joint | 0% | 0% | 0.46% | 2.82% |

Both final errors must be below 0.1. Trace validity requires matching actions, types and termination and passing all value, branch and stopping checks. Joint success requires both.

| Difference (pp) | Answer and 95% interval | Joint and 95% interval |
|---|---:|---:|
| Discrete 333K to 1M | −0.08 [−0.52, 0.38] | Both 0 / 5,000 |
| Affine 333K to 1M | +17.82 [16.48, 19.18] | +2.36 [1.86, 2.84] |
| 1M affine minus discrete | +24.46 [23.22, 25.70] | +2.82 [2.38, 3.28] |

At 1M the affine model answered 1,317 correctly and the discrete model 94. Both solved 44, only affine solved 1,273 and only discrete solved 50. On the 4,684 mutually parseable cases, mean point distances were 0.2753 and 0.5527 and value MAEs were 0.1776 and 0.3332, respectively.

## More iterations, persistent initialization errors

On 4,836 problems requiring updates, immediate returns fell from 88.30% to 12.49% for the larger discrete model. Both sizes answered 87 correctly, with 29 common and 58 unique to each. The four-answer gap came entirely from 164 cases requiring no updates.

| Discrete diagnostics | 333K | 1M |
|---|---:|---:|
| Teacher-forced digit accuracy | 21.55% | 28.30% |
| Teacher-forced action and EOS accuracy | 87.70% | 92.54% |
| REFLECT with predicted values | 566 / 4,836 | 4,231 / 4,836 |
| REFLECT with true values | 4,746 / 4,836 | 4,833 / 4,836 |
| RETURN with predicted values | 4,270 / 4,836 | 604 / 4,836 |
| Mean updates (reference 1.8924) | 0.1670 | 1.4586 |

The first replay failure occurred at initial values one, two and three in 4,396, 543 and 55 cases. Six passed all three. Among 604 early returns, predicted values crossed the threshold 590 times. With frozen weights and true initial values, first-action accuracy reached 99.94%. This intervention covers only the next action.

All 5,000 rounded reference traces passed [precision checks](../333k/precision.json). On 40 sampled 1M traces, CPU full forward and MPS cached decoding agreed on all 4,441 top tokens. [1M diagnostics](initial.json) · [333K diagnostics](../333k/initial.json)

## Multi-step limitations at 1M

| Budget K | Cases | Discrete answers | Affine answers | Discrete joint | Affine joint |
|---|---:|---:|---:|---:|---:|
| 1 | 1,732 | 24 | 541 | 0 | 130 |
| 2 | 1,607 | 29 | 423 | 0 | 8 |
| 3 | 1,661 | 41 | 353 | 0 | 3 |

By actual updates, 134 of the 141 affine successes took one step and seven took two. Neither model passed any of the 1,521 three-step cases. Full action matching dropped 1.98 percentage points for the larger affine model. Gains primarily concern numerical answers under short budgets.

## Timing and scope

| M5 runtime | Discrete 333K | Discrete 1M | Joint affine 333K | Joint affine 1M |
|---|---:|---:|---:|---:|
| Training (s) | 755.75 | 1,113.17 | 84.69 | 141.91 |
| Generation, replay and writing (s) | 28.13 | 61.83 | 4.90 | 4.91 |

At 1M the discrete model took 7.84 times as long to train. Peak physical footprint was 5.08 GB during training and 7.16 GB during validation. Mean reference length including prompts was 217.32 tokens versus 27.45 objects. Runs occurred at different times and early termination affects timing.

Each setting used one seed. Intervals reflect 10,000 paired resamples of validation problems. Samples, updates and approximate parameters match, while compute, representation, V path, readout, loss and FFN width differ. Lines connect observed points only. Use 333K and 1M for matched comparisons. The [six-layer 10M affine run](../../shared/README.md) stands separately. A 10M discrete run would be needed to compare at that size.

[Configuration](config.json) · [Training log](train.jsonl) · [Weights](epoch-3.pt) · [Metrics](validation/metrics.json) · [Predictions](validation/predictions.jsonl) · [Training memory](train-memory.json) · [Validation memory](eval-memory.json)
