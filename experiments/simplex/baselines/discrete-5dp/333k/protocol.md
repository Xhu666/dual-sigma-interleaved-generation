**English** · [简体中文](protocol.zh-CN.md)　|　[UniSigma](../../../../../README.md)

# Protocol · 333K five-decimal discrete baseline

## Question

How well can an ordinary autoregressive Transformer generate an entire trajectory when scalars, points and actions are all tokens? We compare it against the [joint affine model](../../shared/333k/config.json) using its archived epoch-three validation outputs. Problems, parameter counts and updates are comparable. Encoding, sequence length, output layer, attention values, losses and compute differ, precluding a single-factor interpretation.

## Inputs, targets and architecture

The [trainer](../../../simplex/simplex_discrete.py) uses decimal characters without floating-point features. Each action occupies one token. All floating-point inputs and targets have five decimal places including trailing zeros. K stays an integer. A comma separates coordinates, spaces separate adjacent numeric objects and actions delimit numeric strings. The final input token is the space after K. There are no extra numeric delimiters. The [28-entry vocabulary](config.json) retains unused + and e characters.

As in the [object model](../../../train_fixed.py), inputs describe two objective parameters, three vertices, tolerance and budget. Targets include initial values, actions and candidates, the returned point and value, and EOS. Cross-entropy weights all continuation tokens equally and excludes the prompt and padding.

| Setting | Discrete | Joint affine |
|---|---:|---:|
| Parameters | 333,589 | 333,871 |
| Layers, heads, width | 3 / 4 / 96 | 3 / 4 / 96 |
| FFN width | 371 | 314 |
| Positions | RoPE | RoPE |
| Cases per update | 64 | 64 |
| Micro-batch | 64 | 64 |
| Context limit | 1,024 tokens | 128 objects |

The [common protocol](../../README.md) regenerates 100,000 training problems with seed 43, uniform K in {1,2,3} and independent trace checks. Model seed 46 and shuffle seeds 47–49 preserve object-length buckets. Within each effective batch we sort by character count, normalize by valid target count and backpropagate once. AdamW uses weight decay 0.01, gradient clipping at 1, 100 warmup steps to 0.0003 and cosine decay to 0.00003. Three epochs at 1,565 updates give 4,695 steps. Each discrete epoch contains 21,813,515 positions including 13,964,499 targets. The longest sequence has 378 tokens.

## Precision

[Round-trip testing](precision.py) against [full-precision validation traces](../../../data/short-validation.jsonl) recovered every rounded value. Reference lengths average 217.319 tokens and peak at 333. With original prompts, all 5,000 rounded reference outputs passed. Solving again with rounded inputs preserved every action and type sequence, with both final errors below 0.1. These [checks](precision.json) isolate representation precision. The solver produces high-precision labels before encoding rounds inputs and outputs. Free decoding neither enforces precision nor pads or rounds numbers. Scoring uses original prompts and answers.

## Evaluation and analysis

We use the last epoch and all 5,000 validation cases with seed 44. The [evaluator](../../../simplex/evaluate_discrete.py) measures local action and digit accuracy under true prefixes. Free generation uses only prompts grouped by token length in batches of 64. It selects greedily from the full vocabulary until EOS or 1,024 positions. There are no grammar masks, reference completions, solver calls or numerical corrections. The last prefix is repeated for cache shape when necessary and duplicates do not count. Recover tokens from output_ids and the configuration vocabulary.

The [scorer](../../../simplex/scoring.py) records parsing, exact action and type layout including termination, point distance, answer accuracy, trace validity and joint success. A correct answer requires both the Euclidean error of the finite-step return point and absolute error of its function value below 0.1. Validity also checks the full layout and [independent replay](../../../simplex/checker.py) from the predicted history, allowing intermediate errors up to 0.1. Joint success requires both. Malformed outputs and failures stay in the denominator. Teacher forcing and first-step interventions are separate diagnostics.

[Paired analysis](compare_paired.py) matches prompts, reference points, values and update counts. Intervals are the 2.5th and 97.5th percentiles of 10,000 paired draws with seed 46. Differences are joint affine minus discrete in percentage points. These intervals describe validation sampling at one training seed.

The M5 MacBook Air used PyTorch 2.13.0, MPS and FP32. Training and evaluation [monitored physical footprint](train-memory.json) every 0.1 seconds with a 19 GB stop threshold to stay below 20 GB.

[Run commands](../../README.md)
