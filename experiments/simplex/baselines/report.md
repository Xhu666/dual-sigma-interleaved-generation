**English** · [简体中文](report.zh-CN.md)　|　[UniSigma](../../../README.md)

# Five-decimal, shared-σ and dual-σ models on short simplex problems

At 1M, dual σ trained in 117.52 seconds, evaluated 5,000 validation problems in 5.08 seconds and answered 1,524 correctly. The discrete model took 1,113.17 and 61.83 seconds and answered 94 correctly. The difference of 1,430 answers gives a gain of 28.60 percentage points, paired 95% interval [27.28, 29.92].

## Training and inference time

![Training and evaluation times at 333K and 1M](timing.png)

| Size | Model | Parameters | 3 epochs (s) | Evaluation (s) | Discrete / model training | Discrete / model evaluation |
|---|---|---:|---:|---:|---:|---:|
| 333K | Discrete | 333,589 | 755.75 | 28.13 | 1.00 | 1.00 |
| 333K | Shared σ | 333,871 | 84.69 | 4.90 | 8.92 | 5.74 |
| 333K | Dual σ | 333,968 | 82.82 | 4.59 | **9.13** | **6.12** |
| 1M | Discrete | 999,743 | 1,113.17 | 61.83 | 1.00 | 1.00 |
| 1M | Shared σ | 999,896 | 141.91 | 4.91 | 7.84 | 12.58 |
| 1M | Dual σ | 1,000,057 | 117.52 | 5.08 | **9.47** | **12.16** |

Both encoding and generated length affect runtime. The discrete baseline writes floating-point inputs and outputs one character at a time to five decimal places. The mixed models predict a scalar, point or action in one step. Mean reference lengths including input were 217.32 and 27.45 positions, a ratio of 7.92.

As the discrete model grew from 333K to 1M, immediate returns on 4,836 cases requiring updates dropped from [4,270](discrete-5dp/333k/initial.json) to [604](discrete-5dp/1m/initial.json). Mean generated length grew from 56.37 to 115.72 tokens and evaluation took 2.20 times as long. Dual σ generated 17.29 and 18.95 objects, with a time ratio of 1.11.

All six runs used Apple M5, PyTorch 2.13.0 MPS and batches of 64. Training time ends at step 4,695 and excludes preparation and the final checkpoint. Discrete timings include saving the first two checkpoints. Generation time includes decoding, replay, scoring and writing, excluding model loading and teacher forcing. Discrete batches group inputs by length and check completion every 16 positions. Mixed models check every eight. Runs occurred at different times and produced different lengths. Ratios apply to these particular batched procedures.

## Effect of scaling

![Accuracy, joint success and correct prefix length](scaling.png)

| Size | Model | Parsed | First three values correct | Layout and symbols | Answer | Joint | Mean correct prefix |
|---|---|---:|---:|---:|---:|---:|---:|
| 333K | Discrete | 99.94% | 0.10% | 3.86% | 1.96% | 0.00% | 0.10 |
| 333K | Shared σ | 96.08% | 69.70% | 23.54% | 8.52% | 0.46% | 4.05 |
| 333K | Dual σ | 99.84% | 65.42% | 23.48% | 7.98% | 0.22% | 3.42 |
| 1M | Discrete | 99.76% | 0.12% | 7.12% | 1.88% | 0.00% | 0.13 |
| 1M | Shared σ | 93.86% | 76.10% | 21.56% | 26.34% | 2.82% | 5.03 |
| 1M | Dual σ | 100.00% | 75.22% | 35.90% | 30.48% | 4.26% | 5.35 |

Shared σ led in answer accuracy at 333K and dual σ at 1M. The dual-minus-discrete gap grew from 6.02 to 28.60 percentage points. The paired difference in gains was **22.58 points** [21.10, 24.06].

| 333K to 1M | Answer gain (pp) | Paired 95% interval | Joint successes |
|---|---:|---:|---:|
| Discrete | −0.08 | [−0.52, 0.36] | 0 → 0 |
| Shared σ | +17.82 | [16.48, 19.18] | 23 → 141 |
| Dual σ | +22.50 | [21.08, 23.90] | 11 → 213 |

The larger discrete model matched more action, type and termination sequences, yet all three initial values passed in only six cases, up from five. Among cases requiring updates, each discrete model answered 87 correctly. Dual σ rose from 372 to 1,428. All 5,000 rounded reference outputs passed the [precision check](discrete-5dp/333k/precision.json).

## Controls and reproduction

The six archived third-epoch predictions use 100,000 training cases, one to three allowed updates and the same [validation problems](../data/short-validation.jsonl). Inputs, reference update counts and reference answers were matched by case. All models have three layers, four heads and the same hidden width at a given size. Feed-forward width, numeric representation, readout, objective and compute differ. Each system used one seed. Intervals use 50,000 paired resamples over problems. Lines join only observed sizes.

A correct answer requires a parse and both point distance and absolute value error below 0.1. Joint success also requires matching all actions, types and termination and passing numerical replay. Count correct objects up to the first error, including EOS for complete successes. Discrete sequences are parsed into objects before counting, so points and scalars each count once. Failed parses remain in the denominator.

[Discrete protocol](discrete-5dp/1m/protocol.md) · [Shared and dual σ, weights and commands](README.md) · [Scorer](../simplex/scoring.py) · [CSV](results.csv) · [Counts and paired statistics](comparison.json) · [Analysis](compare.py) · [Plot code](plot.py)

Scaling [PDF](scaling.pdf) and [SVG](scaling.svg) · Timing [PDF](timing.pdf) and [SVG](timing.svg)
