**English** · [简体中文](TASKS.zh-CN.md)　|　[UniSigma](README.md)

# Tasks 3 and 4 · Deliverables

The assignment brief covers these tasks on slides 14–18 and in the speaker notes. The [combined report](task3-4/report.pdf) covers Tasks 1–2 on pages 1–7, Task 3 on pages 8–13 and Task 4 on pages 14–15. The A/C comparison also serves as the scale ablation.

## Task 3 · Mathematical analysis and model change

- [x] [Derivation](report/task3-theory.md) and [standalone report](task3-4/writing/task3/task3.pdf) specify the mixed measure, affine integral, Gaussian conditional, joint NLL, normalization, dimensions and masking.
- [x] [Twelve-candidate construction](task3-4/src/counterexample.py) compares global optima for one step at fixed query and geometry. [Numerical results](task3-4/results/counterexample.json) use both decoders.
- [x] [Decoder](simplex/simplex/joint_mixed.py), [feedback](simplex/simplex/evaluate.py) and [checks](task3-4/src/verify.py) cover copying, scale doubling and cancellation. [224 numeric targets](task3-4/results/checks.json) showed at least 50% cancellation. This does not establish causality.
- [x] The [protocol](task3-4/protocol.md), written after validation, predicted higher joint success for C. The [paired gain](task3-4/results/paired.json) was 1.26 percentage points [0.66, 1.86]. One training seed per group limits the interval to problem sampling.

## Task 4 · Matched evaluation and error analysis

- [x] [Archived runs](simplex/task4/) and [1M configurations](task3-4/configs/experiments.json) share three epochs, 4,695 updates and seed 46. The [review set](simplex/data/splits.json) uses seed 20261219 and had been used after selection.
- [x] [Greedy CPU predictions](task3-4/outputs/) start with eight inputs. The [scorer](simplex/simplex/scoring.py) requires both return errors below 0.1 and a valid trace for joint success. Parse failures count.
- [x] [CSV](task3-4/results/summary_abc.csv) and [definitions](task3-4/results/) distinguish MPS training from CPU generation. B changes input format, length, readout and FFN width.

| Model | Parsed | Answer | Valid | Joint | Mean point and value errors (parsed) | Training / evaluation seconds |
|---|---:|---:|---:|---:|---:|---:|
| A Shared σ | 94.74% | 27.18% | 3.20% | 2.84% | 0.27003 / 0.17821 (4,737) | 141.91 / 8.18 |
| B Discrete, five decimals | 99.84% | 2.20% | 0.00% | 0.00% | 0.55361 / 0.35158 (4,992) | 1,113.17 / 128.14 |
| C Dual σ | 99.96% | 30.02% | 4.84% | 4.10% | 0.24237 / 0.16117 (4,998) | 117.52 / 13.10 |

- [x] [Branches](task3-4/results/branches_abc.csv) overlap. [Step counts](task3-4/results/steps_abc.csv) show a net gain of one on two- and three-update cases. Page 13 covers cases 147 and 117. Page 14 covers discrete output and [rounding](task3-4/results/checks_abc.json).
- [x] [Reproduction](task3-4/) · [Report source](task3-4/writing/latex/) · [Defense materials](task3-4/defense/) · [AI assistance](ai_usage.md)

[Early stopping](simplex/runs/), [scaling](simplex/scaling/) and [QM9](qm9/) are reported separately.
