**English** · [简体中文](ai_usage.zh-CN.md)　|　[UniSigma](../../../README.md)

# Research contributions and AI assistance

## Topic and roles

The team chose a branching numerical program with variable slots and proposed separate scales for candidate selection and numeric prediction. Members supplied the simplex report, code, trained weights and the research plan for dual-scale decoding. See the [original snapshot](https://github.com/Xhu666/UniSigma/tree/397a556db8a7febe79e03d2b9d8937873bc4d061). The study reused existing training runs. AI assisted with derivations, new evaluations and presentation materials.

| Stage | Decisions and assistance | Evidence |
| --- | --- | --- |
| Benchmark | The team defined a branching process over actions, scalars and 2D points. AI helped define independent checks. The extension added standard-library generation, solution and replay code. | Earlier work included an independent solver and checker and six injected errors. The extension rebuilt 110,000 traces and checked splits and all six error locations. See [generation records](../data/generation/generation_check.json). |
| Model | Team members chose dual scales and requested sampling. AI assisted with candidate integration, Gaussian likelihoods and implementation. The team conducted training and recorded sampling checks. | Rescoring the main archive gave 3,061 validation and 3,109 test joint successes. Training, stopping and sampling evidence comes from earlier records. The main model was not retrained for this study. |
| Theory | The team specified mixed measures, affine integration, coupling, model inclusion and a one-factor experiment. AI helped construct twelve equidistant candidates, solve both optima and check copying, doubling and cancellation. | [Independent geometry](src/affine_decoder.py) and [actual decoder](src/counterexample.py). Copying agreed on 97,804 targets. Doubling preserved 5,000 greedy trace pairs. See [checks](results/checks.json). |
| Evaluation | AI assisted with selecting matched 1M A/B/C weights, test evaluation, pairing, step and branch analyses and B rounding checks. | A and C gave identical files across repeated greedy runs. B ran once. Original and independent scoring covered 15,000 predictions. All rounded reference outputs passed. See [repeatability](results/repeat_check.json), [rounding](results/checks_abc.json) and [offline replay](results/offline_check.json). |
| Writing | The original seven pages were retained. AI assisted with mathematical and empirical sections, contour plot, script, slides and checks of case numbers, equations and metrics. | Rows 117 and 147 of [A](outputs/A/) and [C](outputs/C/) show contrasting outcomes. [Recheck](src/recheck.py) recalculated seven tables. |

## Scope of evidence

- AI executed the added checks in the computing environment. Claims about prior team work rely on existing reports and records. Automated checks are attributed separately from manual student work.
- The A/C prediction followed historical validation but preceded the new comparison. The review cases had previously served other post-selection comparisons. B, rounding and subgroup diagnostics are supplementary. One seed per model limits intervals to problem sampling.
- The team proposed dual scales. The example proves strict improvement at fixed representations. It does not identify reduced cancellation as the cause of the test gain. Two- and three-step problems gained one success combined.
- The generator used no external language model or reference solver. All model predictions and scores came from project code or archived results. AI assisted with research, implementation, checking and writing.
