**English** · [简体中文](README.zh-CN.md)　|　[UniSigma](../../../../README.md)

# Scaling the shared-σ model to six layers and 10M parameters

The 10M model succeeded jointly on 393 of 5,000 validation cases, 252 more than 1M. One-update cases contributed 223 and two-update cases contributed 29. No three-update case passed.

![Validation NLL, answer accuracy and joint success](scaling.png)

[Vector PDF](scaling.pdf) · [SVG](scaling.svg) · [Statistics and coefficients](scaling.json)

## Matched cases

| Metric | 333K | 1M | 10M |
|---|---:|---:|---:|
| Parameters | 333,871 | 999,896 | 10,026,305 |
| Layers and heads | 3 / 4 | 3 / 4 | 6 / 8 |
| Hidden and FFN width | 96 / 314 | 160 / 605 | 352 / 1456 |
| Teacher-forced validation NLL | −2.2091 | −2.3894 | −2.4455 |
| Teacher-forced symbol accuracy | 91.53% | 88.17% | 94.71% |
| Teacher-forced scalar MAE | 0.6272 | 0.6474 | 0.6477 |
| Teacher-forced mean point distance | 0.2647 | 0.1786 | 0.1300 |
| Parse rate | 96.08% | 93.86% | 94.04% |
| Action, type and termination match | 23.54% | 21.56% | 43.04% |
| Point error < 0.1 | 9.58% | 29.66% | 46.50% |
| Answer accuracy | 8.52% | 26.34% | 41.16% |
| Valid trace | 0.68% | 3.30% | 8.70% |
| Joint success | 0.46% | 2.82% | 7.86% |
| Training seconds | 84.7 | 141.9 | 749.4 |
| Generation, replay and writing seconds | 4.90 | 4.91 | 17.78 |

Each prompt contains eight objects. Greedy decoding chooses the highest mass and writes the conditional mean. Both the point distance and absolute value error must be below 0.1 relative to the finite-step solver. A valid trace matches actions and types and passes replay from the generated history with tolerance 0.1. Joint success requires both. Parse failures count as failures.

Only 10M succeeded on 309 cases and only 1M on 57. Joint success improved by 5.04 percentage points, paired 95% bootstrap interval [4.30, 5.80]. Answer accuracy improved by 14.82 points [13.40, 16.24]. We resampled paired differences 10,000 times with seed 46. These intervals reflect validation sampling only. Each size ran once. Depth, width and head count changed together.

## Allowed and actual updates

| Budget | Cases | 333K joint | 1M joint | 10M joint |
|---|---:|---:|---:|---:|
| K=1 | 1,732 | 17 (0.98%) | 130 (7.51%) | 357 (20.61%) |
| K=2 | 1,607 | 4 (0.25%) | 8 (0.50%) | 36 (2.24%) |
| K=3 | 1,661 | 2 (0.12%) | 3 (0.18%) | 0 |

The solver may stop early. Regrouping by actual update count gives the following results.

| Updates | Cases | 333K joint | 1M joint | 10M joint |
|---|---:|---:|---:|---:|
| 0 | 164 | 8 | 0 | 0 |
| 1 | 1,731 | 14 | 134 | 357 |
| 2 | 1,584 | 1 | 7 | 36 |
| 3 | 1,521 | 0 | 0 | 0 |

Among 1,521 three-update cases, 10M answered 343 correctly and matched the full action and type sequence in 166. Only 363 survived the first update, 52 survived two and none survived all three. Corresponding counts were 329, 24, 0 at 1M and 195, 3, 0 at 333K. Each segment ends immediately before the next REFLECT or RETURN. A surviving prefix has no layout, numerical or branching errors. The first two steps improved even though final joint success stayed at zero.

## Fits and scope

Let x = log₁₀(parameters / 10⁶), using exact counts. We used least squares for NLL and binomial logistic regression for successes out of 5,000, with logit(p) = ln(p / (1 − p)).

- Validation NLL ≈ −2.3228 − 0.1440 x
- logit(answer accuracy) ≈ −1.3869 + 1.1122 x
- logit(joint success) ≈ −3.8882 + 1.4607 x

The plots distinguish observations and fitted lines. Three sizes describe local trends but cannot establish a power law or support a 100M forecast.

[333K](333k/) · [1M](1m/) · [10M](10m/) · [By budget](comparison.json) · [Training and evaluation](../README.md)
