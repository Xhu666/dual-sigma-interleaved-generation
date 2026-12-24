**English** · [简体中文](talk.zh-CN.md)　|　[UniSigma](../../README.md)

# Mixed-object generation and dual-scale decoding in simplex search

These notes follow the [eight-slide presentation](答辩展示.pdf). The original Chinese script has an estimated duration of 4 minutes 37 seconds. Timings below refer to that version.

## Thirty-second overview

A single search trace requires the model to choose an action and predict continuous values. A small example shows how the two gradients can cancel when they share a scale. Two scales retain every distribution of the original model. On 5,000 matched problems, dual scales gained 63 successes, 62 on one-update problems. Multiple updates remain challenging.

## 1. Two decisions in one trace (12 s)

The model must decide what to do next and calculate specific coordinates. Can one scale serve both purposes?

> [Combined report](../report.pdf). [Project snapshot](https://github.com/Xhu666/UniSigma/tree/397a556db8a7febe79e03d2b9d8937873bc4d061)

## 2. Why does the same reflection value lead to different actions? (30 s)

In the first iteration, the reflected value is 0.28125, better than the current best of 1. We therefore try expansion. The same reflection value occurs again in the second iteration, but expansion has already lowered the best value to 0.03125. This time we accept reflection directly.

Choosing the right action requires remembering the updated numerical state.

> [Simplex study](../simplex.pdf), Figure 1 on page 1 and Tables 2–3 on page 2.

## 3. One probability model for commands, scalars and coordinates (37 s)

Each possible command corresponds to a point, function values to a line and 2D coordinates to a plane. Labels distinguish candidates. Each dimension has its own reference measure.

Projecting the query onto a slot gives its conditional mean. Integrating a Gaussian kernel within the slot contributes a factor t for each continuous dimension. The resulting masses are comparable and normalize to slot probabilities.

> Report p. 8. [Farinhas et al., ICLR 2022](https://arxiv.org/abs/2108.02658) and [Simon et al., CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/html/Simon_Adaptive_Subspaces_for_Few-Shot_Learning_CVPR_2020_paper.html).

## 4. Two gradients can cancel exactly (47 s)

Place ten symbols, a scalar slot and a 2D slot at unit distance from the query. For the scalar target shown, multiply the two scales by the square root of 2π and call them t and r.

The dashed orange line represents a shared scale. A is its unique global minimum. The two log-scale gradients are −3/4 and +3/4. Along the shared direction they sum to zero. Once separated, they allow descent to C.

This gap applies only to one step with fixed geometry.

> Report p. 10, Proposition 2. [Plot](../figure.py) · [Calculation](../../experiments/simplex/ablations/src/counterexample.py) · [Results](../../experiments/simplex/ablations/results/counterexample.json)

## 5. Two heads recover the original model exactly (40 s)

We read both scales from one hidden state. Copy A’s weights and intercept to both heads and we recover A for every prefix. Measurements agreed exactly over more than 90,000 targets.

Now double only the copied model’s value scale. Greedy decoding chooses the largest mass and writes back the mean, so the trace stays unchanged. During training, however, the same residual now produces a quarter of the mean gradient. This separates a training effect from greedy behavior at fixed weights.

> Report pp. 9 and 12. [Decoder](../../experiments/simplex/simplex/joint_mixed.py) · [Generation](../../experiments/simplex/simplex/evaluate.py) · [Checks](../../experiments/simplex/ablations/results/checks.json)

## 6. Dual scales gained 1.26 percentage points in joint success (42 s)

We predicted higher joint success for C than A. All three models had about a million parameters and trained for three epochs. Each decoded greedily from the same eight inputs on 5,000 problems.

Only A versus C isolates scale sharing. B produces numbers character by character. Most outputs parsed, but no complete trace passed. Rounding reference outputs to five decimals preserved every success, so output rounding alone cannot explain this result.

The main model’s 62.18% comes from 3.16M parameters and epoch 38. We report it separately.

> Report pp. 7, 11 and 14. [Results](../../experiments/simplex/ablations/results/summary_abc.csv) · [Pairs](../../experiments/simplex/ablations/results/paired_abc.csv) · [Rounding](../../experiments/simplex/ablations/results/checks_abc.json). These are the original post-selection review cases.

## 7. A correct answer can conceal an intermediate error (34 s)

In case 147, A’s reflection point was too far from the required position. C corrected it. In case 117 the situation reversed. C ranked its reflected value second, so it should have accepted reflection directly. It tried expansion first.

All four final answers were correct. Checking intermediate calculations and branches reveals where each model failed.

> Report p. 13. Rows 117 and 147 in [A](../../experiments/simplex/ablations/outputs/A/predictions.jsonl) and [C](../../experiments/simplex/ablations/outputs/C/predictions.jsonl). Cases start at one and trace positions at zero.

## 8. One-update problems account for 62 of 63 extra successes (35 s)

Group problems by actual reference updates. We gained 62 one-step cases. Across 3,160 two- and three-step problems, successes rose from ten to eleven.

We proved that sharing can constrain a single-step fit and observed an overall gain for these checkpoints. Multi-step search remains difficult. Current evidence cannot attribute the gain to reduced gradient cancellation.

> Report pp. 11, 12 and 15. [Steps](../../experiments/simplex/ablations/results/steps_abc.csv) · [Paired comparison](../../experiments/simplex/ablations/results/paired.json) · [Checks](../../experiments/simplex/ablations/results/checks.json). One seed per group. Intervals reflect paired problem sampling.
