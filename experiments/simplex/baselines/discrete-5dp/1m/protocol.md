**English** · [简体中文](protocol.zh-CN.md)　|　[UniSigma](../../../../../README.md)

# Protocol · 1M five-decimal discrete baseline

## Data and models

The original run used the [1M configuration](../../shared/1m/config.json), existing sampler and row order. Seed 43 generated 100,000 problems with K uniform from 1 to 3. Only [5,000 validation cases](../../../data/short-validation.jsonl) from seed 44 were evaluated. The solver labeled and checked each case at full precision. We kept the [discrete](../333k/protocol.md) and [joint affine](../../README.md) interfaces unchanged.

| Setting | Discrete 333K | Discrete 1M | Joint affine 333K | Joint affine 1M |
|---|---:|---:|---:|---:|
| Parameters | 333,589 | 999,743 | 333,871 | 999,896 |
| Layers and heads | 3 / 4 | 3 / 4 | 3 / 4 | 3 / 4 |
| Hidden width | 96 | 160 | 96 | 160 |
| FFN width | 371 | 705 | 314 | 605 |

All four RoPE autoregressive Transformers use seed 46, FP32, AdamW, weight decay 0.01 and clipping at 1. We bucket by object count, batch up to 64 and shuffle examples and batches with seeds 47, 48 and 49. Each epoch has 1,565 updates, totaling 4,695. We warm up to 0.0003 over 100 steps and cosine decay to 0.00003. Only final checkpoints count. We reused the other three archived runs.

[Discrete training](../../../simplex/simplex_discrete.py) formats each float to five decimal places and encodes characters individually. K remains an integer and actions are single tokens. Commas separate coordinates and spaces separate adjacent numbers. Standard embeddings and a full-vocabulary readout optimize mean continuation cross-entropy. Each epoch contains 13,964,499 targets and sequences up to 378 positions. [Rounded references](../333k/precision.json) passed the original checker on all 5,000 cases.

## Evaluation and pairing

The [evaluator](../../../simplex/evaluate_discrete.py) separates teacher-forced accuracy from prompt-only generation. Batch by input length and decode greedily to first EOS or 1,024 tokens without reference lengths, syntax masks or numerical corrections. The output_ids field stores generated token IDs. The first eight objects of sequence preserve the original prompt for scoring.

The [scorer](../../../simplex/scoring.py) records parsing, exact action and type layout including termination, point distance, answer accuracy, trace validity and joint success. A correct answer requires both the Euclidean error of the finite-step return point and absolute error of its function value below 0.1. Validity also checks the full layout and [independent replay](../../../simplex/checker.py) from the predicted history, allowing intermediate errors up to 0.1. Joint success requires both. Malformed outputs and failures stay in the denominator. Teacher forcing and first-step interventions are separate diagnostics.

The [1M comparison](compare_paired.py) matches inputs, reference return points and actual updates. [Scaling analysis](scaling.py) computes both per-case gains and their difference, joint affine gain minus discrete gain. Seed 46 gives 10,000 paired bootstrap draws from empirical differences. The 2.5th and 97.5th percentiles cover validation sampling only. Length, V path, FFN width, objective and compute differ.

The [first-decision diagnostic](initial.py) replaces the three predicted initial values with true values on cases requiring updates, then predicts just the next action. It also checks cached MPS choices on 40 traces with full-sequence CPU inference. Weights stay fixed.

[Run commands](../../README.md)
