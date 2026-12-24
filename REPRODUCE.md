**English** · [简体中文](REPRODUCE.zh-CN.md)　|　[UniSigma](README.md)

# Reproducing UniSigma

Start at the repository root. Use Python 3.12 and choose fresh output directories under `work/`. The simplex and QM9 experiments have separate dependencies. All commands below use archived data and weights unless explicitly described as training.

## 1. Replay predictions with the standard library

```bash
python3 -B task3-4/src/offline.py
python3 -B task3-4/src/affine_decoder.py
```

The first command independently replays 15,000 sequences. Look for `passed_audit: true` and joint counts of **142, 0 and 205** for A, B and C. The second checks the fixed-geometry example in [Task 3](task3-4/).

## 2. Rescore the main experiments

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r simplex/requirements.txt
python simplex/demo.py
python simplex/verify_report.py
python task3-4/src/recheck.py --root . --out work/rescore
```

On Windows use `.venv\Scripts\Activate.ps1` in PowerShell. The demo generates case 45. The next script checks the splits and rescores the three early-stopped models. The last rebuilds [seven tables](task3-4/results/) from predictions and recorded timings. To regenerate the reference splits separately, run `python task3-4/origin/generate.py . --out work/splits`.

## 3. Generate from checkpoints

For the main result, start at the root with the environment active.

```bash
cd simplex
python -m simplex.evaluate runs/3.16m/best.pt --device cpu --split test --output work/test-316m
```

The published counts are 4,162 correct answers and 3,109 joint successes out of 5,000. Inspect `free.thresholds["0.1"].both` and `free.joint` in the new `metrics.json`. For the three-epoch A/B/C test, use the [paired evaluation commands](task3-4/README.md) from the root. For validation and sampling see [simplex](simplex/).

**Optional 31.6M checkpoint.** Only this fixed-budget checkpoint is stored in two binary parts. Run the next block from `simplex/`. The first command joins the parts once. It refuses to overwrite an existing file. The second evaluates the assembled checkpoint.

```bash
python -c "from pathlib import Path; d=Path('control-3epochs/31.6m'); Path('work').mkdir(exist_ok=True); open('work/31.6m.pt','xb').write((d/'last.pt.part1').read_bytes()+(d/'last.pt.part2').read_bytes())"
python -m simplex.evaluate work/31.6m.pt --device cpu --split validation --output work/val-31.6m
```

## 4. Train from scratch or study scaling

| Goal | Entry point | Selection |
| --- | --- | --- |
| Main simplex models | [train.py and environment](simplex/) | Minimum validation NLL, see [policies](simplex/runs/) |
| Three-epoch controls | [Shared, discrete and dual σ](simplex/task4/) | Epoch 3, 4,695 updates |
| Scaling | [Three selected checkpoints](simplex/scaling/) · [Five fixed-budget models](simplex/control-3epochs/) | Validation only |
| QM9 | [Prepare data, train and evaluate](qm9/) | Epoch 3, 2,481 updates |

The repository includes prepared QM9 splits. The optional raw-data conversion needs a separate SDF and property CSV. The simplex test set was previously used for checkpoint comparisons after selection. Each configuration has one training seed. Device, library version and floating-point order can affect decoding, stopping and timing. A replay of saved predictions cannot establish training reproducibility across seeds.
