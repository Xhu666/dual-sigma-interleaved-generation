**English** · [简体中文](README.zh-CN.md)

![UniSigma • Unified modeling of discrete and continuous objects](report/figures/unisigma.svg)

<div align="center">

[Quick start](#quick-start)　·　[Reproduction guide](REPRODUCE.md)　·　[Model](simplex/simplex/joint_mixed.py)　·　[Documentation](#documentation)　·　[Download ZIP](https://github.com/Xhu666/UniSigma/archive/refs/heads/main.zip)

</div>

# UniSigma · Unified modeling of discrete and continuous objects

A Nelder–Mead solver issues a reflection command, computes a two-dimensional point, then evaluates a scalar function. **Can a single autoregressive model predict all three, with one position per object?**

UniSigma embeds symbols, scalars and vectors in a common space. A Transformer reads their history. A joint decoder predicts which object comes next and, for a continuous object, its value. We study this approach with [Nelder–Mead optimization](simplex/), where a checker can replay each step, and [QM9](qm9/), where the model predicts molecular symbols and 3D coordinates.

## How the model works

![The 333K model and the value path inside one attention head](report/figures/architecture.en.png)

*The 333K model from slide 11. Each of four heads concatenates a 24D value vector with a 24D slice of the original embedding. The diagram shows a single conditional scale. The dual-σ decoder learns separate slot and value scales.*

Here are three consecutive predictions from test case 45. The table rounds values to four decimal places for display. The model reads and writes continuous values directly.

| Output | Command | 2D point | Function value |
| --- | --- | --- | --- |
| Prediction | `REFLECT` | `(0.4797, 0.7711)` | `0.4872` |
| Representation | A learned point | A point on an affine plane | A point on an affine line |

1. **Unified embedding.** The [embedding layer](simplex/simplex/joint_mixed.py) looks up symbols and maps numeric objects through affine transformations. Each object occupies one position, regardless of its dimension.
2. **Joint decoding.** The [Transformer](simplex/simplex/model.py) produces a query. The decoder evaluates a Gaussian kernel at each symbol and integrates it along the scalar line and the coordinate plane. Normalizing these masses gives a distribution over ten symbols and two continuous slots.
3. **Two scales.** The slot scale $\sigma_s$ controls the probabilities of the candidates. The value scale $\sigma_v$ describes uncertainty within the chosen continuous slot. [Greedy decoding](simplex/simplex/evaluate.py) feeds back the conditional mean. Stochastic decoding draws from the conditional distribution.

[Derivation and gradients](report/task3-theory.md) · [Twelve-candidate counterexample](task3-4/src/counterexample.py) · [Parameter copying and scale interventions](task3-4/results/checks.json)

## Quick start

Run these commands from the repository root with Python 3.12. The first command needs only the standard library. It replays archived predictions for three models.

```bash
python3 -B task3-4/src/offline.py
```

To generate a complete trajectory on CPU, load the 3.16M checkpoint in an isolated environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r simplex/requirements.txt
python simplex/demo.py
```

The demo reads the first eight objects of case 45. It calls the reference solver only after generation ends. Inspect `sequence`, `replay_error` and `joint` in the output. The [reproduction guide](REPRODUCE.md) covers rescoring predictions, generating from weights and training from scratch.

## Results

### Can the model solve a problem from start to finish?

Each problem allows one to three simplex updates. A correct answer requires both the Euclidean error of the returned point and the absolute error of the function value to be below 0.1. **Joint success** also requires the entire trace to pass [independent replay](simplex/simplex/checker.py). We selected checkpoints by validation negative log-likelihood (NLL) and decoded greedily on the same 5,000 test problems.

| Early-stopped model | Selected epoch | Answer accuracy | Joint rate | Joint successes |
| --- | ---: | ---: | ---: | --- |
| [333K](simplex/runs/333k/) | 29 | 70.80% | 42.48% | [2,124 / 5,000](simplex/runs/333k/test/metrics.json) |
| [1M](simplex/runs/1m/) | 41 | 80.28% | 55.82% | [2,791 / 5,000](simplex/runs/1m/test/metrics.json) |
| [3.16M](simplex/runs/3.16m/) | 38 | **83.24%** | **62.18%** | [3,109 / 5,000](simplex/runs/3.16m/test/metrics.json) |

The 3.16M model answered 4,162 problems correctly. Of these, 1,053 failed an intermediate check. Case 439 in the [report](task3-4/report.pdf) illustrates this distinction. [Training and stopping policies](simplex/runs/) differed across sizes. The test set had previously been used to compare checkpoints after selection.

### What changes when the two scales are learned separately?

We fixed the parameter budget at about 1M and trained for three epochs (4,695 updates). Models A and C share the same backbone. Model B also changes the encoding, sequence length and network configuration, so it provides a system-level comparison.

| Three-epoch model | Answer accuracy | Joint rate | Joint successes |
| --- | ---: | ---: | ---: |
| [A · Shared σ](task3-4/outputs/A/) | 27.18% | 2.84% | 142 |
| [B · Discrete, five decimals](task3-4/outputs/B/) | 2.20% | 0.00% | 0 |
| [C · Dual σ](task3-4/outputs/C/) | 30.02% | **4.10%** | **205** |

Dual σ solved **63 more problems** than shared σ, a gain of **1.26 percentage points**. One-step problems accounted for 62 of those 63. The [paired 95% interval](task3-4/results/paired_abc.csv) was 0.66 to 1.86 percentage points. With one training seed per model, it captures only variation across problems. [Breakdown by step count](task3-4/results/steps_abc.csv) · [Full comparison](task3-4/)

### Additional experiments

- **Scaling.** We extrapolated to 10M from [three early-stopped models](simplex/scaling/). A separate [five-size study](simplex/control-3epochs/) tested forecasts at 3.16M and 31.6M after three epochs. The 31.6M model fell 11.45 percentage points below its predicted validation joint success rate.
- **Molecular modeling.** We trained six models of about 333K parameters from scratch on QM9 for three epochs. Dual σ, shared σ and a local UniGenX baseline passed all checks in 7.89%, 7.38% and 4.39% of cases. The checks cover layout, SMILES validity and atom separation. Chemical stability remains untested. [QM9 results](qm9/)

## Documentation

| Topic | Where to start |
| --- | --- |
| Reproduction | [Guide](REPRODUCE.md) · [Environment and commands](simplex/) · [Data splits](simplex/data/splits.json) |
| Theory | [Affine subspaces and dual σ](report/task3-theory.md) · [References](report/task3-references.bib) · [Study protocol](task3-4/protocol.md) |
| Implementation | [Solver](simplex/simplex/solver.py) · [Decoder](simplex/simplex/joint_mixed.py) · [Training](simplex/train.py) · [Scoring](simplex/simplex/scoring.py) |
| Model size | [Selected checkpoints](simplex/runs/) · [Early stopping](simplex/scaling/) · [Three-epoch forecasts](simplex/control-3epochs/) |
| Validation studies | [Baselines](simplex/task4/) · [Paired report](simplex/task4/report.md) · [Shared σ](simplex/task4/shared/) · [Dual σ and first errors](simplex/task4/sigma/) |
| Discrete baseline | 333K [protocol](simplex/task4/discrete-5dp/333k/protocol.md) and [report](simplex/task4/discrete-5dp/333k/report.md) · 1M [protocol](simplex/task4/discrete-5dp/1m/protocol.md) and [report](simplex/task4/discrete-5dp/1m/report.md) |
| Paired test | [Theory and experiments](task3-4/) · [Predictions](task3-4/outputs/) · [Data dictionary](task3-4/results/) |
| QM9 | [Methods](qm9/) · [Six checkpoints](qm9/runs/) · [Paired contrasts](qm9/comparison.json) |
| Project notes | [Checklist](TASKS.md) · [Talk script](task3-4/defense/逐页讲稿.md) · [Q&A](task3-4/defense/答辩问答.md) · [Report integration](task3-4/writing/integrate/) · AI assistance [I](ai_usage.md) and [II](task3-4/ai_usage.md) |

[中文主页](README.zh-CN.md) · Original Chinese materials · [Full report](task3-4/report.pdf) · [Tasks 1–2](report/report.docx) · [Overleaf project](task3-4/writing/Overleaf.zip)
