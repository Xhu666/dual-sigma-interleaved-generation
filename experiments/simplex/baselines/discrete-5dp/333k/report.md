**English** · [简体中文](report.zh-CN.md)　|　[UniSigma](../../../../../README.md)

# Paired comparison of discrete and joint affine models at 333K

Of 5,000 short validation cases, the discrete model parsed 4,997 but answered only 98 correctly, with no valid traces. The joint affine model answered 426 correctly and passed both checks on 23. The largest difference arose in the three function values before the first update.

## Conditions

Both autoregressive RoPE models have three layers, four heads and width 96. They share 100,000 training cases, K uniform from 1 to 3, seed 46, three epochs, batches of 64 and 4,695 updates. We reused the archived affine predictions. The discrete decoder encodes scalar and coordinate values character by character to five decimals, with one token per action. Both use original prompts and references for scoring.

[Protocol](protocol.md) · [Configuration](config.json) · [Log](train.jsonl) · [Weights](epoch-3.pt) · [Paired results](comparison.json)

## Free generation

All 5,000 cases count, including parse failures. Differences are affine minus discrete in percentage points with paired 95% bootstrap intervals.

| Metric | Discrete 333,589 | Joint affine 333,871 | Difference and interval |
|---|---:|---:|---:|
| Parsed | 4,997 (99.94%) | 4,804 (96.08%) | −3.86 [−4.40, −3.34] |
| Actions, types and termination | 193 (3.86%) | 1,177 (23.54%) | +19.68 [18.38, 20.98] |
| Point distance < 0.1 | 172 (3.44%) | 479 (9.58%) | +6.14 [5.20, 7.08] |
| Answer | 98 (1.96%) | 426 (8.52%) | +6.56 [5.72, 7.40] |
| Valid trace | 0 | 34 (0.68%) | +0.68 [0.46, 0.92] |
| Joint | 0 | 23 (0.46%) | +0.46 [0.28, 0.66] |

Both final point and value errors must be below 0.1. A valid trace matches the actions and types and passes independent replay. On 4,802 mutually parseable cases, mean point distances were 0.5454 and 0.3505 and value MAEs were 0.3561 and 0.2077 for discrete and affine respectively.

| Budget K | Cases | Discrete answers | Affine answers | Discrete joint | Affine joint |
|---|---:|---:|---:|---:|---:|
| 1 | 1,732 | 20 | 131 | 0 | 17 |
| 2 | 1,607 | 32 | 129 | 0 | 4 |
| 3 | 1,661 | 46 | 166 | 0 | 2 |

K caps updates. Of 23 joint affine successes, eight required zero updates, 14 one and one two. Neither model completed a three-update problem.

## Failures at initialization

The reference averaged 1.8924 updates, the discrete model 0.167 and the affine model 1.8854. The discrete model made no updates on 4,425 cases, so its high parse rate includes many short outputs.

- All three initial values passed in five discrete cases and 3,485 affine cases. The discrete model failed at the first value 4,558 times.
- Of 4,836 cases requiring updates, the discrete model immediately returned on 4,270. Its predicted values actually met the stopping threshold on 3,625. The first predicted value was zero 2,137 times and one 1,307 times.
- On these same cases it selected REFLECT 566 times (11.70%). Providing true five-decimal initial values to the frozen model raised this to 4,746 (98.14%). This diagnostic is excluded from the table.
- With true prefixes the discrete model matched 107,705 / 499,871 digits (21.55%) and 32,413 / 36,959 actions and end markers (87.70%). The affine model matched 33,830 / 36,959 actions and end markers (91.53%).

The first validation problem has threshold 0.00717 and initial values near 3.90333, 3.61130 and 5.88051. The discrete model emitted 1.00000, 1.00006 and 1.00000, then RETURN. This case also has a stopping decision error, so threshold crossings cannot explain all premature returns.

[Initial decisions](initial.json) · [Metrics](validation/metrics.json) · [Discrete tokens](validation/predictions.jsonl) · [Affine outputs](../../shared/333k/validation/predictions.jsonl)

## Costs and interpretation

| Measure | Discrete | Joint affine |
|---|---:|---:|
| Mean length including input | 217.32 tokens | 27.45 objects |
| Training | 755.75 s | 84.69 s |
| Generation, replay and writing | 28.13 s | 4.90 s |

On M5 the discrete model peaked at 3.95 GB in training and 1.95 GB in validation. Historical runs occurred at different times and the discrete model often stopped early.

All rounded references passed. Re-solving rounded inputs preserved actions and types. [Rounding](precision.json) alone cannot account for the gap. Encoding, length, V path, readout, loss and FFN width differ. Each configuration used one seed, limiting conclusions to these systems.
