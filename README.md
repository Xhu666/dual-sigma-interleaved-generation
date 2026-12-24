![UniSigma · Unified modeling of discrete and continuous objects](docs/figures/unisigma.svg)

<div align="center">

**English** · [简体中文](README.zh-CN.md)　 | 　[Research guide](docs/README.md) · [Theory](docs/theory.md) · [Model](experiments/simplex/simplex/joint_mixed.py) · [Checkpoints](experiments/simplex/runs/) · [Reproduction](REPRODUCE.md)

</div>

**UniSigma** is an autoregressive Transformer that models discrete symbols, scalars and vectors in a shared space. Each object occupies **one sequence position**. At every step, the model predicts which kind of object comes next and, for a continuous object, its value.

## Architecture

![A unified embedding feeds each Transformer layer. The decoder scores symbols, scalars and points from one query.](docs/figures/architecture.en.png)

*The 333K model processes `REFLECT` → `(0.5, 0.5)` → `0.28125` in three positions. The diagram shows the shared-scale decoder. UniSigma splits the scale into two learned outputs.*

1. **Unified affine embeddings.** In the simplex model, symbols are learned points, scalars lie on a line and 2D coordinates lie on a plane. The [decoder](experiments/simplex/simplex/joint_mixed.py) reuses the embedding bases to project a single query onto each continuous space and recover its conditional mean.
2. **Direct access to input embeddings.** Each [attention head](experiments/simplex/simplex/model.py#L61-L83) concatenates its projected value vector with a slice of the original embedding. The same attention weights retrieve contextual features and the original embedding slice.
3. **Dual-σ joint decoding.** The decoder integrates a Gaussian kernel over each candidate space and normalizes the resulting masses. The slot scale $\sigma_s$ controls object selection. The value scale $\sigma_v$ controls uncertainty in the predicted value.

$$
p(j,y\mid h)=\pi_j(h;\sigma_s)\,\mathcal{N}\!\left(y;\mu_j(h),\sigma_v^2 I_{d_j}\right)
$$

For a discrete symbol, only the slot probability $\pi_j$ remains. Tying $\sigma_s=\sigma_v$ recovers the shared-scale model. Learning them separately lets the two losses favor different scales. [Derivation](docs/theory.md) · [Counterexample](experiments/simplex/ablations/src/counterexample.py) · [Scale interventions](experiments/simplex/ablations/results/checks.json)

## Experiments

- **[Nelder–Mead search](experiments/simplex/).** On 5,000 problems, the 3.16M checkpoint selected at epoch 38 reached **83.24%** answer accuracy. In **62.18%** of all cases, both the answer and the full trace passed independent checks.
- **[Scale ablation](experiments/simplex/ablations/).** At 1M parameters and three training epochs, joint success rose from **2.84% to 4.10%** with dual σ. One-step problems accounted for 62 of 63 additional successes. Each model used one training seed.
- **[QM9](experiments/qm9/).** We trained six models from scratch to jointly predict SMILES symbols and 3D atomic coordinates conditioned on molecular polarizability.

## Quick start

Run the bundled 3.16M checkpoint on CPU from the repository root with Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r experiments/simplex/requirements.txt
python experiments/simplex/demo.py
```

[Training and inference](experiments/simplex/README.md) · [Scaling](experiments/simplex/control-3epochs/) · [Baselines](experiments/simplex/baselines/) · [Reproduction guide](REPRODUCE.md)
