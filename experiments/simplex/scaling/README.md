**English** · [简体中文](README.zh-CN.md)　|　[UniSigma](../../../README.md)

# Scaling and extrapolation

The three models used the same 5,000 validation cases. We selected the lowest validation joint NLL and generated from eight input objects. The charts use full-trace success to mean a correct answer and valid trace (`joint`).

![Joint success and 10M projections](joint.png)

| Size | Validation answer | Validation joint | Joint on 1,521 three-update cases |
|---|---:|---:|---:|
| 333K | 71.38% | 41.66% | 15.98% |
| 1M | 80.58% | 54.36% | 36.09% |
| 3.16M | 83.54% | 61.22% | 40.50% |

With n equal to the parameter count divided by 1,000,057, the saturating fit is p(n) = 0.682281 − 0.138681 × n^(−0.592762). At 10,026,658 parameters it predicts 64.69%. Extending the last slope on a logarithmic size axis gives 68.09%. Neither estimate has been tested under this stopping policy.

![Gap to the fitted ceiling on logarithmic axes](joint-loglog.png)

The vertical axis shows the fitted ceiling minus observed success. Three observations determine three free parameters exactly, leaving no independent test of a power law. Joint success rose by 12.70 percentage points from 333K to 1M and 6.86 points from 1M to 3.16M. Paired resampling over problems (20,000 draws) gives 95% intervals [11.46, 13.94] and [5.68, 8.02]. These intervals cover only problem sampling. See [training policies](../runs/).

- [Measurements](measured.csv) · [Paired statistics](paired.csv) · [Fits and forecasts](scenarios.csv)
- [Validation NLL](nll.png) · [Answer accuracy](answer.png) · [Three updates](three.png)
- Run `python scaling/analyze.py` from `experiments/simplex/` to write tables to `work/scaling/`. Optional `python scaling/plot.py` and `python scaling/loglog.py` update the archived plots here and require rsvg-convert.
- The [three-epoch study](../control-3epochs/) uses a separate budget.
