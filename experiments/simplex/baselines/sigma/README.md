**English** · [简体中文](README.zh-CN.md)　|　[UniSigma](../../../../README.md)

# Shared and dual σ on short simplex problems

**Scaling dual σ from 333K to 10M increased the mean correct prefix from 3.42 to 6.23 objects, answer accuracy from 7.98% to 40.48% and joint success from 0.22% to 8.86%.** At 1M the dual-scale model improved all three measures over shared σ. At 10M more dual-σ traces survived through object 11, but nearly the same number survived through object 12.

All models used 100,000 training and 5,000 validation problems, budgets of one to three updates and three training epochs. Dual σ learns slot and value scales jointly. We trained the 1M and 10M dual models from scratch and reused four archived runs. The 10M models have six layers and eight heads. We retained parse failures and used no test data.

## How many consecutive objects are correct?

Exclude the eight inputs. Count each scalar, point, action or end marker as one object. Stop at the first wrong action, type, replay value or final answer. Reference outputs span 7–32 objects, averaging 19.45. A complete success includes EOS. Solid bars indicate an error on the next object and hatched bars indicate successful completion.

![Correct prefix length by size](prefix-distribution.png)

| Size | Shared mean | Dual mean | Dual − shared, 95% interval | Median S / D | Max S / D | At least 16 correct S / D |
|---|---:|---:|---:|---:|---:|---:|
| 333K | 4.05 | 3.42 | −0.63 [−0.71, −0.55] | 4 / 4 | 18 / 15 | 1 / 0 |
| 1M | 5.03 | 5.35 | +0.31 [0.21, 0.41] | 4 / 4 | 19 / 21 | 14 / 33 |
| 10M | 5.59 | 6.23 | +0.64 [0.52, 0.77] | 5 / 5 | 21 / 28 | 70 / 86 |

At 10M, dual σ had a longer correct prefix on 1,602 problems, tied on 2,327 and fell short on 1,071. Both medians were 5. On the 4,836 cases requiring updates, the mean rose from 5.69 to 6.32. Comparing each number directly to the reference instead of replay yields means of 4.81 and 5.13, a smaller gain in the same direction.

## What happens at object 12?

![Fraction correct through each position](prefix-through.png)

Each denominator includes every reference reaching that position, even when the model failed earlier. The chart covers 16 objects and the [table](prefix-by-position.csv) extends to 32.

| 10M | Correct through 11 | Finished at 11 | Need object 12 | First error at 12 | Correct through 12 |
|---|---:|---:|---:|---:|---:|
| Shared σ | 1,160 | 66 | 1,094 | 615 | 479 |
| Dual σ | 1,385 | 102 | 1,283 | 802 | 481 |

Dual σ led by 225 cases at 11. Of these, 36 came from short traces ending there. Among continuing traces the lead shrank from 189 to two because dual σ made 187 more first errors at 12. The surviving sets differ, so these totals alone cannot compare the two models on identical inputs at that position.

**The most frequent first errors for 10M dual σ occurred at 5, 6 and 12**, with 850, 845 and 802 cases, or 49.94% of validation combined. At 5, 846 errors involved reflection points. At 6, all 845 were scalar replay failures. At 12, 660 involved reflection points, 141 return points and one a missing return instruction. Reflection coordinates merit closer analysis.

## Size and fitted curves

![Validation loss, answer accuracy and joint success](scaling.png)

Correct answers require point and value errors below 0.1. Valid traces match actions, types and termination and pass replay from generated states. Joint success requires both.

| Size | Model | Val NLL ↓ | Layout and symbols | Answer | Valid trace | Joint |
|---|---|---:|---:|---:|---:|---:|
| 333K | Shared σ | −2.209 | 23.54% | 8.52% | 0.68% | 0.46% |
| 333K | Dual σ | −2.144 | 23.48% | 7.98% | 0.26% | 0.22% |
| 1M | Shared σ | −2.389 | 21.56% | 26.34% | 3.30% | 2.82% |
| 1M | Dual σ | −2.480 | 35.90% | 30.48% | 5.26% | 4.26% |
| 10M | Shared σ | −2.445 | 43.04% | 41.16% | 8.70% | 7.86% |
| 10M | Dual σ | −2.631 | 48.96% | 40.48% | 9.90% | 8.86% |

| Dual − shared, percentage points | Answer difference, 95% interval | Joint difference, 95% interval |
|---|---:|---:|
| 333K | −0.54 [−1.48, 0.40] | −0.24 [−0.44, −0.04] |
| 1M | +4.14 [2.76, 5.52] | +1.44 [0.86, 2.02] |
| 10M | −0.68 [−2.08, 0.74] | +1.00 [0.18, 1.82] |
| Difference in gains, 333K to 10M | −0.14 [−1.80, 1.52] | +1.24 [0.40, 2.06] |

Both methods gained similar answer accuracy with scale. Dual σ gained more joint success from a lower starting point. Curves describe only the three observed sizes. Intervals use 50,000 paired resamples over validation cases and exclude training variation because each run used one seed.

## How many multi-step problems were solved?

The solver can stop before the budget expires. Cells count joint successes by actual reference updates.

| Updates | Cases | 333K S / D | 1M S / D | 10M S / D |
|---|---:|---:|---:|---:|
| 0 | 164 | 8 / 3 | 0 / 0 | 0 / 30 |
| 1 | 1,731 | 14 / 8 | 134 / 203 | 357 / 370 |
| 2 | 1,584 | 1 / 0 | 7 / 10 | 36 / 41 |
| 3 | 1,521 | 0 / 0 | 0 / 0 | 0 / 2 |
| Total | 5,000 | 23 / 11 | 141 / 213 | 393 / 443 |

Of 50 additional successes at 10M, 30 required no updates. On the remaining problems, shared σ achieved 393 / 4,836 (8.13%) and dual σ 413 / 4,836 (8.54%). The gain was 0.41 percentage points with a 95% interval of [−0.41, 1.24]. Only two three-step cases passed with dual σ, [rows 1,929 and 3,935](../../control-3epochs/10m/validation/predictions.jsonl). Scaling extends correct prefixes, while reliable multi-step solution remains difficult.

## Reproduction and records

- [Settings and commands](../README.md) · [1M](../../control-3epochs/1m/last.pt) · [10M](../../control-3epochs/10m/last.pt)
- [Per-case prefix and first error](prefix-per-problem.csv) · [Histogram](prefix-histogram.csv) · [By position](prefix-by-position.csv)
- [Paired intervals](prefix.json) · [Scaling](scaling.json) · [By updates](iterations.json)
- Vector figures for [length](prefix-distribution.pdf), [positions](prefix-through.pdf) and [scaling](scaling.pdf).
