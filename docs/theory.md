**English** · [简体中文](theory.zh-CN.md)　|　[UniSigma](../README.md)

# From affine subspace integration to dual-σ decoding

[Simplex study](../paper/simplex.pdf) · [Research guide](README.md) · [Counterexample and measurements](../experiments/simplex/ablations/) · [BibTeX](references.bib) · [Implementation](../experiments/simplex/simplex/joint_mixed.py)

**Research question.** What constraint arises when a model uses one scale both to choose an object and to estimate its value?

A solver emits `REFLECT`, a point and a function value, then compares values to decide whether to expand or take another action. The model must choose among symbols, scalars and points and predict accurate values for numeric objects. When the two losses push the same scale in opposite directions, its gradient can vanish.

Splitting the conditional scale preserves every distribution available to the shared model and removes direct coupling at the scale output. Section 4 gives a hand-computable example. The backbone and query remain shared. The effect on accuracy needs a matched A/C comparison.

## 1. Evidence from seven papers

Loza and Farinhas motivate the probability model, Simon the geometric scores, and Kendall and Seitzer the scale analysis. Equation numbers refer to the linked versions. Sections 2–5 derive the forms used in this repository.

| Reference | Relevant result | Application here |
| --- | --- | --- |
| Loza et al., [multivariateGPT](https://arxiv.org/html/2505.21680v2), 2025 preprint, §§2.2–2.3, Eqs. 5–8 | The joint likelihood factors into a category probability and a conditional value density. | This is the closest factorization. Their model has classification and distribution heads. Our scores and means use the same query and affine spaces. |
| Golkar et al., [xVal](https://arxiv.org/pdf/2310.02989), 2023 preprint, §§2.1–2.2, Fig. 1 | A learnable direction can encode numbers continuously for a numeric readout. | We also learn a plane for 2D points and reuse input bases for decoding. |
| Farinhas et al., [Sparse Communication via Mixed Distributions](https://arxiv.org/pdf/2108.02658), ICLR 2022, §3.2, Definitions 1–2 | A direct sum measure accommodates faces of different dimensions. Select a face and then a density within it. | We use a tagged disjoint union. Their probability simplex and our Nelder–Mead search triangle are distinct mathematical objects. |
| Simon et al., [Adaptive Subspaces for Few-Shot Learning](https://openaccess.thecvf.com/content_CVPR_2020/papers/Simon_Adaptive_Subspaces_for_Few-Shot_Learning_CVPR_2020_paper.pdf), CVPR 2020, Eqs. 2–3 | Projection residuals to class-specific affine subspaces can drive softmax classification. | Dimensions vary here. Gaussian integration contributes a dimension term and projection coordinates predict values. |
| Zhou et al., [Value Residual Learning](https://aclanthology.org/2025.acl-long.1375.pdf), ACL 2025, Eq. 5 | ResFormer adds weighted projected values from the first and current layers. | We concatenate each head’s slice of the original embedding with its current V. Both the source and combination differ. |
| Kendall et al., [Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics](https://arxiv.org/pdf/1705.07115), CVPR 2018, Eqs. 8–10 | Task-level classification and regression scales influence likelihood and training weights. | Both scales here depend on the prefix. The slot scale also controls the dimension term, so it does more than adjust softmax temperature. |
| Seitzer et al., [On the Pitfalls of Heteroscedastic Uncertainty Estimation with Probabilistic Neural Networks](https://arxiv.org/pdf/2203.09168), ICLR 2022, §3.2 | Inverse variance weights Gaussian mean gradients and can undertrain some examples. | Both scale variants exhibit this effect. Identify the affected steps by examining errors for each numeric role. |

These papers motivate the factorization, representation and optimization analysis. The projection integral, comparison and example below are project derivations. We make no priority claim for the architecture as a whole.

## 2. One output space for symbols and numbers

Let $h$ be the final Transformer hidden state for a given prefix and $q=W_qh+b_q$ the decoding query. We omit time indices. This output query has a different role from Q within attention.

| Candidate $j$ | Dimension $d_j$ | Representation |
| --- | ---: | --- |
| Each action, `RETURN`, `<EOS>` | 0 | One learned point per symbol |
| `SCALAR`, e.g. a function value | 1 | An affine line |
| `POINT`, e.g. a reflection point | 2 | An affine plane |

**Probability space.** Let $J$ be a finite set of labeled candidates. Let $\mathbb R^0$ contain one element of unit mass under $\lambda_0$. For positive $d$, use Lebesgue measure $\lambda_d$. The output space and reference measure are

$$
\mathcal X=\bigsqcup_{j\in J}\bigl(\{j\}\times\mathbb R^{d_j}\bigr),
\qquad
\nu=\sum_{j\in J}\delta_j\otimes\lambda_{d_j}.
$$

Following the direct sum construction of Farinhas et al. and the category–value factorization of Loza et al., write $p(j,y\mid h)=\pi_j(h)f_j(y\mid h)$, with $f_j=1$ for symbols. Integrate each continuous density to obtain a mass before comparing candidates. This avoids comparing a pointwise density with a discrete probability. Tags distinguish intersecting spaces, although the embedding at an intersection need not uniquely identify its tag.

**Units.** Divide numbers by the common training RMS $S\approx5.0303$. All $y$ below use normalized units. Cross-dimensional comparisons depend on the choice of measure and units. Changing units requires consistent changes to scales and densities. [Final scoring](../experiments/simplex/simplex/scoring.py) uses original units.

**Shared bases.** Let $E_j(y)=b_j+U_j y$. Assume full column rank and orthonormalize each numeric basis so that $U_j^\top U_j=I_{d_j}$. Given the class, $U_j^\top(E_j(y)-b_j)=y$ is an exact left inverse at the embedding layer. This constrains columns within each basis. Symbols may have nonzero inner products with numeric directions, and line and plane directions can overlap. Attention and feed-forward layers need not preserve this inverse.

## 3. From distances to slot probabilities and loss

### 3.1 Projection onto a candidate

Using the subspace distance of Simon et al., define the coordinates, projected point and residual distance

$$
\mu_j=U_j^\top(q-b_j),\qquad
z_j=b_j+U_j\mu_j,\qquad
D_j^2=\lVert q-z_j\rVert^2.
$$

For a symbol set $z_j=b_j$ with no continuous coordinates. Since $U_j^\top(q-z_j)=0$ and the columns are orthonormal,

$$
\lVert q-E_j(y)\rVert^2
=D_j^2+\lVert y-\mu_j\rVert^2.
$$

The first term measures distance to the candidate space. The second measures value error within it. This decomposition yields a closed-form integral.

### 3.2 Integrate before normalizing

Take a positive slot scale $\sigma_s(h)$ and an unnormalized Gaussian kernel of equal amplitude for every class. Integrating over all coordinates gives

$$
\begin{aligned}
M_j
&=\int_{\mathbb R^{d_j}}
  \exp\left(-\frac{\lVert q-E_j(y)\rVert^2}{2\sigma_s^2}\right)
  \,\mathrm d\lambda_{d_j}(y)\\
&=\exp\left(-\frac{D_j^2}{2\sigma_s^2}\right)
  (\sqrt{2\pi}\,\sigma_s)^{d_j},\\
a_j&=\log M_j=d_j\log(\sqrt{2\pi}\,\sigma_s)-\frac{D_j^2}{2\sigma_s^2},
\qquad
\pi_j=\frac{\exp(a_j)}{\sum_{i\in J}\exp(a_i)}.
\end{aligned}
$$

For equal dimensions the dimension term cancels under softmax. For an equidistant scalar and symbol, the mass ratio is $\sqrt{2\pi}\,\sigma_s$. Changing the scale can reverse the ranking even when the query stays fixed.

The implementation expands $-D_j^2/2$, omitting the common $-\lVert q\rVert^2/2$ and retaining $q^\top b_j-\lVert b_j\rVert^2/2+\lVert\mu_j\rVert^2/2$. Dividing by $\sigma_s^2$ and adding the dimension term yields the same softmax. The coordinate term is zero for symbols.

### 3.3 Values conditional on the chosen slot

**A · Shared σ.** Normalizing the same kernel within the selected slot gives mean $\mu_j$ and covariance $\sigma_s^2 I_{d_j}$.

**C · Dual σ.** Retain $\pi_j$ and $\mu_j$, then use a separate positive $\sigma_v(h)$ for scalars and points. Both coordinates share the scale. Each conditional density integrates to one, hence

$$
\sum_{j\in J}\int \pi_j f_j(y\mid h)\,\mathrm d\lambda_{d_j}(y)
=\sum_{j\in J}\pi_j=1.
$$

Dual σ defines the joint distribution by multiplying slot mass by conditional density. Unequal scales preclude interpreting both terms as one isotropic Gaussian kernel.

Let $k$ be the target and $e=\mu_k-y$ the residual. The per-position NLL is

$$
\ell=\underbrace{-\log\pi_k}_{\ell_s}
+\underbrace{d_k\log(\sqrt{2\pi}\,\sigma_v)
+\frac{\lVert e\rVert^2}{2\sigma_v^2}}_{\ell_v}.
$$

For a discrete target $\ell_v=0$. Given eight input objects $x_{1:8}$, write $x_t=(j_t,y_t)$ with $h_t$ determined solely by $x_{<t}$. For a trajectory ending normally at $T$, the conditional joint density is

$$
p(x_{9:T}\mid x_{1:8})=\prod_{t=9}^{T}\pi_{j_t}(h_t)\,f_{j_t}(y_t\mid h_t).
$$

Training conditions on reference prefixes and averages over valid batch targets including EOS and excluding padding. A continuous density can exceed one, so joint NLL can be negative.

## 4. Which constraint does dual σ remove?

### 4.1 Shared σ is a special case

Write $s=\log\sigma_s$ and $v=\log\sigma_v$. A uses one linear readout with $s=v$. C uses two readouts of the same $h$.

$$
s=w_s^\top h+c_s,\qquad v=w_v^\top h+c_v.
$$

Hold the backbone, query and subspaces fixed. Copy A’s scale weights and bias into both C readouts. For every prefix, all $\pi_j$ and $f_j$ coincide. At fixed hidden width C therefore represents every conditional distribution of A. The two scales start at 0.1 and update independently. Width $H$ adds $H+1$ parameters, or 97 at 333K.

This inclusion concerns representation. Finite-budget optimization and generalization also depend on the training process and data.

### 4.2 Scale gradients

Treating the mean and log scale as separate outputs gives

$$
\frac{\partial\ell_v}{\partial\mu_k}=\frac{e}{\sigma_v^2},
\qquad
g_v=\frac{\partial\ell_v}{\partial v}
=d_k-\frac{\lVert e\rVert^2}{\sigma_v^2}.
$$

At fixed residual, doubling the scale reduces the mean gradient by a factor of four. This inverse-variance weighting, discussed by Seitzer et al., occurs in both groups.

With $q$, $b_j$ and $U_j$ fixed, $\partial a_j/\partial s=d_j+D_j^2/\sigma_s^2$ and softmax cross-entropy give

$$
g_s=\frac{\partial\ell_s}{\partial s}
=\sum_j\pi_j\left(d_j+\frac{D_j^2}{\sigma_s^2}\right)
-\left(d_k+\frac{D_k^2}{\sigma_s^2}\right).
$$

A receives $g_s+g_v$ at its shared output. C receives the two derivatives separately. Opposite signs can weaken or cancel the shared gradient at a position.

### 4.3 A cancellation example

In two dimensions use a scalar line $E(y)=(y,0)$, a symbol $b=(0,2)$ and query $q=(0,0)$. Set both scales to one and target the scalar. The distances are zero and two. Section 3 gives symbol probability

$$
p=\frac{e^{-2}}{\sqrt{2\pi}+e^{-2}}.
$$

The projected scalar mean is zero. Set $y=\sqrt{1+3p}$ to obtain

$$
g_s=(1-p)\cdot 1+p\cdot 4-1=3p,\qquad
g_v=1-y^2=-3p.
$$

The shared derivative vanishes despite two nonzero partial derivatives. Moving by $(\Delta s,\Delta v)=(-\varepsilon,+\varepsilon)$ changes the loss to first order by $-6p\varepsilon$. A sufficiently small positive step decreases it. A stationary point on the shared line can therefore admit a descent direction with two scales.

**Scope.** The example fixes query and embeddings at one position. Real training averages batches, uses AdamW and clips gradients. The query and backbone can update even when the shared-scale derivative vanishes. The example makes no prediction about test accuracy.

### 4.4 Remaining shared paths

At fixed scales, the direct query gradient is

$$
\nabla_q\ell=
\frac{\sum_j\pi_j z_j-z_k}{\sigma_s^2}
+\frac{z_k-E_k(y)}{\sigma_v^2}.
$$

The slot and value terms both update the query, shared state and geometric representations. The implementation uses `detach().clone()` only to initialize the second intercept. Both losses backpropagate through the backbone.

**Inference prediction.** Change only $\sigma_v$ at fixed weights. Greedy decoding selects the maximum-probability slot and feeds back $\mu_j$ for numeric objects. Neither operation uses $\sigma_v$. With consistent tie-breaking and finite values, induction over prefixes gives identical trajectories. Sampling feeds back $\mu_j+\sigma_v\xi$ with standard normal $\xi$, so the conditional distribution changes. Retraining also changes the query and backbone, allowing different greedy outputs.

## 5. Access to the original embedding in every layer

For head $r$, let $A$ be its causal attention matrix from Q and K, $V$ the current projected values and $E^{(r)}$ the original embedding slice. Concatenating along the feature axis gives

$$
A\,\operatorname{concat}(V,E^{(r)})
=\operatorname{concat}(AV,AE^{(r)}).
$$

The same attention weights retrieve contextual features and original embeddings. The embedding already includes normalization of numeric units and affine encoding but bypasses the current LayerNorm. The output projection learns how to combine the two. A wrong attention address affects both channels, so the extra path cannot guarantee exact copying. Keep this path in both A and C to isolate the scale change.

## 6. Code map

| Quantity | Implementation | What to inspect |
| --- | --- | --- |
| Units $S$ and targets | [Data](../experiments/simplex/simplex/data.py#L55-L85) · [Solver](../experiments/simplex/simplex/solver.py#L1-L35) | Common training RMS, one object per point |
| $b_j,U_j,E_j$ | [Scalar](../experiments/simplex/simplex/joint_scalar.py#L53-L67) · [Mixed](../experiments/simplex/simplex/joint_mixed.py#L19-L39) | Normalize the scalar direction and orthogonalize the plane columns |
| Input concatenated with V | [Decoder](../experiments/simplex/simplex/joint_scalar.py#L69-L83) · [Block](../experiments/simplex/simplex/model.py#L61-L83) | Follow value_embedding, payload and torch.cat |
| Projection and $a_j$ | [Symbols and line](../experiments/simplex/simplex/joint_scalar.py#L93-L117) · [Plane](../experiments/simplex/simplex/joint_mixed.py#L44-L53) | masses stores log scores and log_width contributes the dimensional term |
| $\ell_s+\ell_v$ | [Loss](../experiments/simplex/simplex/joint_mixed.py#L55-L69) · [Training](../experiments/simplex/train.py#L44-L51) | logsumexp minus selected gives slot loss. Only numeric positions use conditional loss. |
| $s,v$ | [SplitSigmaDecoder](../experiments/simplex/simplex/joint_mixed.py#L72-L96) | slot scores candidates. value supplies the conditional Gaussian width and precision. |
| Teacher forcing and generation | [Evaluation](../experiments/simplex/simplex/evaluate.py#L31-L114) · [Scoring](../experiments/simplex/simplex/scoring.py#L43-L101) | Diagnose local errors with true prefixes and whole traces with free generation |

## 7. From theory to a controlled comparison

A and C isolate the scale change. B tests a discrete alternative. See the [paired evaluation](../experiments/simplex/ablations/) for all three groups. The following were original proposals. Treat known three-epoch validation results as exploratory. Record the hypothesis, size, seed, budget and decision rule before inspecting any new outcomes.

| Level | Prediction | Criterion |
| --- | --- | --- |
| Implementation | Copying A into both C heads preserves the distribution. | Compare probabilities, means, scales and per-position NLL on identical prefixes. Investigate weights and implementation if the agreed tolerance is exceeded. |
| Mechanism | Changing only the value scale leaves greedy generation invariant. | Compare objects and stopping positions. Inspect slot scale, means, cache and decoding if they differ. |
| Training | One possible hypothesis is higher teacher-forced type accuracy for C at fixed budget. | Specify type accuracy in advance. If C does not exceed A, this prediction lacks support. Report reflection-point error and joint success separately. |

**Practical controls**

- The [333K configuration](../experiments/simplex/control-3epochs/333k/config.json) illustrates the budget. Match backbone, data order, effective batch size, optimizer, schedule, checkpoint selection and decoding. Report extra parameters and separate early stopping from fixed epochs.
- [Fixed training](../experiments/simplex/train_fixed.py) uses `--shared` for A and defaults to C. [Evaluation](../experiments/simplex/simplex/evaluate.py) detects the extra scale in the [saved weights](../experiments/simplex/baselines/). The [main training script](../experiments/simplex/train.py) uses early stopping.
- Use `teacher_forced.type_correct / teacher_forced.targets` for broad types, grouping all discrete actions. Use `teacher_forced.symbol.correct / teacher_forced.symbol.targets` for specific symbols. Measure `reflect_point_distance` at true reflection positions without filtering by predicted type.
- Report `free.joint / free.samples` on [5,000 test cases](../experiments/simplex/data/splits.json), retaining failures and disclosing previous post-selection comparisons. Scaling and QM9 provide complementary evidence.
- Supply forecasts, actual settings, predictions and counterexamples together. If type accuracy rises but joint success falls, examine actions, numerical errors and the first replay failure.

**Follow-up.** The [actual protocol](../experiments/simplex/ablations/protocol.md) chose epoch-three 1M weights and free-generation joint success as the primary outcome. See the [twelve-candidate example](../experiments/simplex/ablations/results/counterexample.json), [interventions](../experiments/simplex/ablations/results/checks.json), [paired analysis](../experiments/simplex/ablations/results/paired.json), [references](references.bib) and [AI assistance record](../experiments/simplex/ablations/ai_usage.md).
