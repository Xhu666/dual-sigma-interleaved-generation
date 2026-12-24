**English** · [简体中文](README.zh-CN.md)　|　[UniSigma](../../README.md)

# Unified modeling on QM9

The simplex model handles commands, scalars and 2D points. Here we model SMILES symbols and 3D coordinates conditioned on polarizability α. We trained every model from a random initialization on QM9. This tests whether the method applies to another task. No simplex weights were transferred.

## Matched budgets

All six models used the same local split, batch order and seed 46. Training lasted three epochs (2,481 updates). We adjusted feed-forward widths to match approximately 333K parameters. Our local UniGenX comparison retains a 20-step diffusion head for coordinates and predicts slots autonomously. We did not use official checkpoints or benchmark scores.

| Model | Parameters | Layout | Valid SMILES | Atom separation | Joint pass |
|---|---:|---:|---:|---:|---:|
| [Local UniGenX](runs/unigenx/) | 333,228 | 93.14% | 13.92% | 29.62% | 580 / 4.39% |
| [Value concatenation](runs/value/) | 333,120 | 94.24% | 15.70% | 32.51% | 723 / 5.47% |
| [Joint scoring and conditional σ](runs/integral/) | 333,103 | 99.57% | 20.52% | 30.14% | 913 / 6.91% |
| [Both changes](runs/both/) | 332,995 | 99.49% | 21.46% | 30.95% | 871 / 6.59% |
| [Shared σ](runs/affine/) | 332,890 | 87.06% | 19.50% | 34.87% | 975 / 7.38% |
| [Dual σ](runs/split/) | 332,963 | 98.03% | 20.35% | 37.31% | 1,043 / 7.89% |

![QM9 model comparison](comparison.png)

Each of 13,219 test conditions provides only α. We sampled once with seed 2026, counting every case. At each step the model chooses a symbol, XYZ or EOS without forced coordinate insertion or grammar retries. Layout requires termination, at least one atom and exactly one XYZ after each atom with none elsewhere. RDKit parses and sanitizes SMILES. Geometry requires termination, complete finite coordinates and all interatomic distances above 0.4 Å. Passing these minimum checks establishes neither chemical stability nor agreement with the target α.

Dual σ gained 3.50 percentage points over local UniGenX, with a molecule-paired 95% interval of [2.92, 4.09]. It gained 0.98 points [0.35, 1.61] over joint scoring alone, which had higher layout accuracy. Against shared σ the layout gain was 10.97 points and the joint gain was 0.51 points [−0.11, 1.14]. The latter remains uncertain. Intervals reflect molecule sampling only.

## Data and provenance

- [Prepared data](data/prepared.json) contains train, valid and test arrays of 52,880, 13,219 and 13,219 rows. Each row gives molecule ID, α, explicit-hydrogen SMILES tokens and XYZ in atom order.
- The [manifest](data/split-manifest.json) records IDs. After matching atom order we shuffled with seed 42 and split 80/10/10. Half the training partition was reserved for a property classifier. We have not established equivalence to an official split.
- Source material comes from Ramakrishnan et al., [QM9 data](https://doi.org/10.6084/m9.figshare.978904_D12) (CC0) and the [data paper](https://doi.org/10.1038/sdata.2014.22). The repository contains the exact preprocessed subsets used here.
- Each run stores epoch-three weights, configuration, training log, free samples, geometry diagnostics and timings. In [comparison.json](comparison.json), `split_minus` means dual σ minus the named comparator.

## Reproduction

Run from `experiments/qm9/` in an isolated Python 3.12 environment. The original runs used MPS on Apple Silicon. Switching to CPU or CUDA or changing software can affect sampling and timing.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
python compare.py
```

[compare.py](compare.py) pairs archived records and first-coordinate diagnostics by ID, writing `work/comparison.json`. It uses 50,000 resamples of molecule-level differences. Geometry is evaluated separately on 1,024 molecules with fixed symbols.

To rebuild the optional inputs, place `qm9.sdf` and `qm9.sdf.csv` in the same directory and run `python prepare.py /path/to/raw`. The [preprocessor](prepare.py) checks ID order against the manifest and writes `work/rebuilt/prepared.json`. Training reads the packaged split by default.

Generate with two released checkpoints.

```bash
python experiment.py generate split --device mps
python experiment.py generate unigenx --device mps
```

Train and evaluate a new checkpoint.

```bash
python experiment.py train split --device mps --output work/retrained-split
python experiment.py generate split --device mps --checkpoint work/retrained-split/epoch-3.pt --output work/retrained-split
```

Choose `split`, `affine`, `unigenx`, `value`, `integral` or `both`. The configuration comes from `runs/NAME/config.json`. Use a new training directory and a destination without previous evaluation files. Omitting `--checkpoint` always selects the published epoch-three weights.

- Average `layout`, `valid`, `nonoverlap` and `joint` in `free.jsonl` for the table.
- `teacher.jsonl` records slot decisions under reference prefixes. Applicable models store scale distributions in `sigma.json`.
- `geometry.jsonl` measures coordinate generation with the correct symbols fixed.

[Models](models.py) · [Dual-σ head](split_model.py) · [UniGenX variants](hybrid.py) · [Sampling and scoring](sampling.py) · [Evaluation](measure.py)
