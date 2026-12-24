**English** · [简体中文](qa.zh-CN.md)　|　[UniSigma](../../README.md)

# Questions about dual-scale decoding

**Opening.** To generate a reflection point, the model must select the 2D slot and predict both coordinates. The two objectives can push a shared scale in opposite directions. Separate scales preserve the original distributions and strictly lower loss in a hand-computable example. On 5,000 matched problems the dual-scale model gained 63 successes, 62 of them on one-update problems.

## 1. How does the ablation isolate the effect of the two scales?

The main model uses two scales for autonomous generation. We study what this separation changes. We prove that C contains the shared model A, construct a strict improvement and check the implementation under matched budgets. The paired evaluation reuses A and C and adds five-decimal discrete B under the same scorer. B changes representation and length as well.

## 2. Why does a discrete action depend on continuous history?

Both reflections in the example give 0.28125. At first this beats the best value of 1, so expansion follows. After expansion the best is 0.03125 and second best is 1. The same reflected value now lies between them, so we accept reflection. The reflection value alone cannot determine the next action.

## 3. How can a symbol probability be compared to a coordinate density?

Give each of ten symbols a labeled zero-dimensional slot and give scalars and points their own continuous slots. Use the measure for each dimension, with unit mass on a zero-dimensional singleton. Integrate the kernel within each slot to get comparable masses $M_j$, then use $\pi_j=M_j/\sum_i M_i$. Cross-dimensional comparisons require fixed units. We normalize with training RMS $S\approx5.0303$.

## 4. Why does the Gaussian integral depend on dimension?

Orthonormal columns and a perpendicular projection residual give $\|q-E_j(y)\|^2=D_j^2+\|y-\mu_j\|^2$. Each coordinate contributes $\sqrt{2\pi}\sigma_s$, giving

$$
M_j=\exp\left(-\frac{D_j^2}{2\sigma_s^2}\right)(\sqrt{2\pi}\sigma_s)^{d_j}.
$$

With $t=\sqrt{2\pi}\sigma_s$, the masses of an equidistant symbol, scalar slot and point slot have ratio $1:t:t^2$. The scale can change their ranking.

## 5. Is the distribution still normalized?

Yes. $\sigma_s$ determines slot probabilities and $\sigma_v$ the conditional Gaussian standard deviation. Each density integrates to one, so $\sum_j\int\pi_j f_j=\sum_j\pi_j=1$. The heads share query, embeddings and backbone. We have not tested interval coverage or established calibration.

## 6. Can even the optimum shared scale be worse?

Take twelve equidistant candidates with projected mean zero and target scalar $y=1/(2\sqrt{2\pi})$. Let $r=\sqrt{2\pi}\sigma_v$. The single-step NLL is

$$
L(t,r)=\log(10/t+1+t)+\log r+\frac{1}{8r^2}.
$$

For $t=r=e^x$ the objective is strictly convex in $x$ and stationary at zero. Slot and value gradients of −3/4 and +3/4 cancel. The independent optimum is $(\sqrt{10},1/2)$, lowering the loss by about 0.812 nat for this fixed query and geometry only.

## 7. How do we recover A in C? Why can training still fall short?

Copy the scale weights and intercept to both heads and keep all other parameters. Every prefix then gives identical probabilities and conditionals. Across 97,804 targets, maximum absolute differences in probabilities, means, log scales and losses were zero. Inclusion establishes representational capacity. Finite optimization and generalization depend on training.

## 8. Why split a scale that greedy decoding ignores?

Training uses mean gradient $(\mu_k-y)/\sigma_v^2$. Doubling the scale at fixed residual quarters that gradient and can change learning. At inference the greedy rule still selects the largest probability and writes the mean. All 5,000 paired traces matched. Sampling uses $\mu_j+\sigma_v\xi$, so its distribution changes.

## 9. Why 62.18% for the main model and only 4.10% for C?

The first figure uses 3.16M parameters and epoch 38. The scale comparison uses two 1M models at epoch three, with 100,000 training problems, seed 46, three layers, four heads, width 160, 4,695 updates and identical greedy decoding. C adds 160 weights and one intercept. Estimate the effect only from A versus C. The test cases were used for prior post-selection review.

## 10. How do we obtain 1.26 percentage points? Is multi-step search more reliable?

Joint success requires a correct answer and valid trace. C alone passed 147 cases and A alone passed 84, so $(147-84)/5000=1.26\%$, a rise from 2.84% to 4.10%. The 95% interval [0.66, 1.86] covers only problem sampling. Across 3,160 two- and three-update cases, successes rose from ten to eleven. This is insufficient evidence of improved multi-step reliability. Each model has one training seed.

## 11. Can reduced cancellation explain the gain? What else fails?

Cancellation is possible. At epoch three, 10.11% of A’s 60,622 numeric targets had opposite-signed scale partials. For nonzero denominators let $\rho=1-|g_s+g_v|/(|g_s|+|g_v|)$. Only 224 targets (0.37%) reached $\rho\ge1/2$. This is a local diagnostic at one checkpoint. In case 117, C’s own $f_B=0.42260\le f_R=0.48896<f_G=1.73841$ required accepting reflection. It tried expansion first, failing the trace despite a correct answer.

## 12. Did five-decimal rounding cause zero joint successes for B?

Of 4,992 parseable outputs, 110 answered correctly. The first value at position 8 caused 4,411 first replay failures. Only eight cases passed all three initial values. Encoding and decoding true outputs at five decimals with original prefixes preserved all 5,000 joint successes. Reference output rounding alone cannot explain the result. Input rounding may still influence predictions. Length, loss and network details also differ.

**Evidence.** The [report](../report.pdf) covers the example on page 10, paired outcomes and steps on 11, checks on 12, cases 117 and 147 on 13 and discrete and branch analyses on 14–15. See [counterexample](../../experiments/simplex/ablations/results/counterexample.json), [pairs](../../experiments/simplex/ablations/results/paired.json), [mechanisms](../../experiments/simplex/ablations/results/checks.json) and [rounding](../../experiments/simplex/ablations/results/checks_abc.json).
