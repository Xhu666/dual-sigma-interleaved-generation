**English** · [简体中文](protocol.zh-CN.md)　|　[UniSigma](../README.md)

# Task 3 · Protocol for additional comparisons

Written after reviewing the three-epoch validation results and before the new tests. This is an internal analysis plan, without external registration.

1. Compare A (shared) and C (separate) with the same 1M backbone, seed 46 and three epochs. Pair all 5,000 test problems in original order (seed 20261219). Decode once per case, greedily, with tolerance 0.1 and failures included. Prior post-selection comparisons preclude a fresh blind test. The 1M size offers a discrete baseline and more successes than 333K. Validation results informed selection.
2. We predict higher joint success for C. Independent scale optimization and prior validation motivate this direction, which theory alone cannot guarantee. C−A ≤ 0 fails to support it. Resample binary paired differences 50,000 times with seed 20261221. Use percentiles 2.5 and 97.5. If the interval contains zero, report direction and uncertainty only. Actual reference updates, NLL, parsing, answer, validity, continuous errors and costs are secondary. Intervals describe problem sampling.
3. Copy a trained A head to both C readouts. At valid teacher-forced positions, probabilities, means, scales and per-position NLL should agree in double precision within atol=1e−8 and rtol=1e−7. Changing only $v=\log\sigma_v$ to $v+\log 2$ should preserve slot probabilities, means and greedy outputs. The continuous NLL change should be $d\log 2-3\lVert e\rVert^2/(8\sigma_v^2)$. Investigate copying, arithmetic, cache and decoding if results differ. Also record the proportion of numeric targets with opposite scale partials in A.
4. If weights or environments are unavailable, retain independent numerical checks and historical validation, clearly marking measured scope. Treat all existing validation evidence as exploratory.

[Results](README.md)
