**English** · [简体中文](REPRODUCE.zh-CN.md)　|　[UniSigma](README.md)

# Reproducing UniSigma

Start at the repository root. Use Python 3.12 and choose fresh output directories under `work/`. The simplex and QM9 experiments have separate dependencies. All commands below use archived data and weights unless explicitly described as training.

## 1. Replay predictions with the standard library

```bash
python3 -B experiments/simplex/ablations/src/offline.py
python3 -B experiments/simplex/ablations/src/affine_decoder.py
```

The first command independently replays 15,000 sequences. Look for `passed_audit: true` and joint counts of **142, 0 and 205** for A, B and C. The second checks the fixed-geometry example in [the scale ablation](experiments/simplex/ablations/).

## 2. Rescore the main experiments

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r experiments/simplex/requirements.txt
python experiments/simplex/demo.py
python experiments/simplex/verify_report.py
python experiments/simplex/ablations/src/recheck.py --root . --out work/rescore
```

On Windows use `.venv\Scripts\Activate.ps1` in PowerShell. The demo generates case 45. The next script checks the splits and rescores the three early-stopped models. The last rebuilds [seven tables](experiments/simplex/ablations/results/) from predictions and recorded timings. To regenerate the reference splits separately, run `python experiments/simplex/data/generation/generate.py . --out work/splits`.

## 3. Generate from checkpoints

For the main result, start at the root with the environment active.

```bash
cd experiments/simplex
python -m simplex.evaluate runs/3.16m/best.pt --device cpu --split test --output work/test-316m
```

The published counts are 4,162 correct answers and 3,109 joint successes out of 5,000. Inspect `free.thresholds["0.1"].both` and `free.joint` in the new `metrics.json`. For the three-epoch A/B/C test, use the [paired evaluation commands](experiments/simplex/ablations/README.md) from the root. For validation and sampling see [simplex](experiments/simplex/).

**Optional 31.6M checkpoint.** Only this fixed-budget checkpoint is stored in two binary parts. Run the next block from `experiments/simplex/`. The first command joins the parts once. It refuses to overwrite an existing file. The second evaluates the assembled checkpoint.

```bash
python -c "from pathlib import Path; d=Path('control-3epochs/31.6m'); Path('work').mkdir(exist_ok=True); open('work/31.6m.pt','xb').write((d/'last.pt.part1').read_bytes()+(d/'last.pt.part2').read_bytes())"
python -m simplex.evaluate work/31.6m.pt --device cpu --split validation --output work/val-31.6m
```

## 4. Train from scratch or study scaling

| Goal | Entry point | Selection |
| --- | --- | --- |
| Main simplex models | [train.py and environment](experiments/simplex/) | Minimum validation NLL, see [policies](experiments/simplex/runs/) |
| Three-epoch controls | [Shared, discrete and dual σ](experiments/simplex/baselines/) | Epoch 3, 4,695 updates |
| Scaling | [Three selected checkpoints](experiments/simplex/scaling/) · [Five fixed-budget models](experiments/simplex/control-3epochs/) | Validation only |
| QM9 | [Prepare data, train and evaluate](experiments/qm9/) | Epoch 3, 2,481 updates |

The repository includes prepared QM9 splits. The optional raw-data conversion needs a separate SDF and property CSV. The simplex test set was previously used for checkpoint comparisons after selection. Each configuration has one training seed. Device, library version and floating-point order can affect decoding, stopping and timing. A replay of saved predictions cannot establish training reproducibility across seeds.
