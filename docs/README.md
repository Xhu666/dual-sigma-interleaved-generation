**English** · [简体中文](README.zh-CN.md)　|　[UniSigma](../README.md) · [Reproduction](../REPRODUCE.md)

# UniSigma research guide

UniSigma models discrete symbols and continuous objects in a shared embedding space. The [simplex benchmark](../experiments/simplex/) makes individual numerical decisions observable. The [QM9 study](../experiments/qm9/) applies the same modeling approach to symbols and 3D coordinates.

## Model and theory

| Research question | Explanation and implementation |
| --- | --- |
| How can a symbol, a scalar and a point share one output distribution? | [Affine subspace integration](theory.md) · [Scalar embedding](../experiments/simplex/simplex/joint_scalar.py) · [Joint decoder](../experiments/simplex/simplex/joint_mixed.py) |
| How does attention retrieve the original input? | [Architecture diagram](figures/architecture.en.png) · [Attention block](../experiments/simplex/simplex/model.py) |
| When does a shared scale constrain the fit? | [Counterexample](../experiments/simplex/ablations/src/counterexample.py) · [Analytic and numerical optima](../experiments/simplex/ablations/results/counterexample.json) |
| What changes when only the value scale changes? | [Intervention protocol](../experiments/simplex/ablations/protocol.md) · [Implementation](../experiments/simplex/ablations/src/verify.py) · [Measurements](../experiments/simplex/ablations/results/checks.json) |

## Experimental evidence

| Study | Selection and scope | Resources |
| --- | --- | --- |
| Nelder–Mead search | Select the lowest validation NLL, then score answers and replay entire traces. | [Data and splits](../experiments/simplex/data/) · [Solver](../experiments/simplex/simplex/solver.py) · [Checker](../experiments/simplex/simplex/checker.py) · [Checkpoints](../experiments/simplex/runs/) |
| Scaling | Compare early-stopped fits separately from forecasts at a fixed training budget. | [Three early-stopped models](../experiments/simplex/scaling/) · [Five sizes at epoch three](../experiments/simplex/control-3epochs/) |
| Baselines | Compare shared σ, dual σ and five-decimal character encoding on validation cases. | [Training configurations](../experiments/simplex/baselines/) · [Accuracy and cost](../experiments/simplex/baselines/report.md) · [First errors](../experiments/simplex/baselines/sigma/) |
| Scale ablation | Compare 1M checkpoints at epoch three on the same 5,000 test cases. Only the shared and dual models isolate scale sharing. | [Study](../experiments/simplex/ablations/) · [Predictions](../experiments/simplex/ablations/outputs/) · [Tables and definitions](../experiments/simplex/ablations/results/) |
| QM9 | Train six models from scratch on the same molecular split. | [Method](../experiments/qm9/) · [Models](../experiments/qm9/runs/) · [Paired comparisons](../experiments/qm9/comparison.json) |

The simplex test set previously served for post-selection comparisons. Each configuration used one training seed. Paired intervals describe variation across examples.

## Research materials

[Manuscript and sources](../paper/) · [Bibliography](references.bib) · [AI assistance](ai_usage.md) · [Ablation contributions](../experiments/simplex/ablations/ai_usage.md)
