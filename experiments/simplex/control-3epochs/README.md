**English** · [简体中文](README.zh-CN.md)　|　[UniSigma](../../../README.md)

# Scaling forecasts after three epochs

Dual-σ checkpoints are available for [333K](333k/last.pt), [1M](1m/last.pt), [3.16M](3.16m/last.pt), [10M](10m/last.pt) and [31.6M](31.6m/). Follow the [reproduction guide](../../../REPRODUCE.md) to join the two parts of the 31.6M checkpoint. See [baselines](../baselines/) for shared σ and discrete baselines.

Every model trained for 4,695 updates with seed 46. The learning rate peaked at 0.0003 after 100 warmup steps and followed a cosine schedule. We evaluated epoch three on the same 5,000 validation problems after training on the same 100,000 cases. We held out model sizes and did not use test problems.

The [timestamped forecast](forecast.json) fit 333K, 1M and 10M before training the other models. It predicted 3.16M by interpolation and 31.6M by extrapolation.

| Size | Val NLL | Answer | Joint | Forecast joint |
|---|---:|---:|---:|---:|
| 333K | −2.144 | 7.98% | 0.22% | Fit point |
| 1M | −2.480 | 30.48% | 4.26% | Fit point |
| 3.16M | −2.402 | 32.66% | 5.60% | 4.97% |
| 10M | −2.631 | 40.48% | 8.86% | Fit point |
| 31.6M | −2.411 | 36.44% | 5.56% | 17.01% |

![Three-size forecasts and five-size refit](scaling.png)

For n = parameters / 1,000,000, logistic regression gives logit(p) = −3.632778 + 1.365787 log₁₀(n) for joint success. Fitting validation NLL directly gives L = −2.647285 + 0.167216 n^(−1.004142). Both new measurements, −2.402 and −2.411, exceed their predictions of −2.595 and −2.642.

| NLL fit | Power law with floor | Log-linear |
|---|---:|---:|
| Held-out RMSE | 0.2126 | 0.2988 |
| Five-size RMSE | 0.0819 | 0.1250 |
| Five-size R² | 0.7301 | 0.3708 |
| Leave-one-size-out RMSE | 0.1882 | 0.2511 |

The power law gives lower errors here, but its exponent shifts from 1.004 to 4.459. At 31.6M joint success fell 11.45 percentage points short. The update budget, width-to-depth ratio and single training seed limit any claim of a stable exponent.

[NLL fits](nll-comparison.png) · [Training loss and time](training-loss.png) · [Epochs](training-epochs.csv) · [Errors](results.csv) · [Parameters and cross-validation](results.json)

Each size has a configuration, training log and per-case validation predictions. From `experiments/simplex/`, run `python control-3epochs/refit.py` to rebuild the fits in `work/control-3epochs/`. Train with `python train_fixed.py 3.16m --device mps`. Other sizes are 333k, 1m, 10m and 31.6m. CPU and CUDA are also supported.
