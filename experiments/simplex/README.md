**English** · [简体中文](README.zh-CN.md)　|　[UniSigma](../../README.md)

# Nelder–Mead search with dual σ

[The baseline archive](baselines/) includes the shared-σ, five-decimal discrete and dual-σ checkpoints, configurations and validation records after three epochs. The [paired 1M test](ablations/) is archived separately.

Run commands from `experiments/simplex/`. The training data, weights and individual predictions are included. See [training histories](runs/), [early-stopping fits](scaling/) and the [fixed-budget forecasts](control-3epochs/).

## Environment

Use a separate Python 3.11 or 3.12 environment. For CPU use the following commands.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
```

On Windows activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell. For NVIDIA GPUs install a compatible CUDA build of PyTorch in the environment before installing the other requirements. The [original CUDA environment](installed.txt) used torch 2.13.0+cu126. The three-epoch scaling study used MPS. Software, hardware, arithmetic order and random number generators can affect trajectories and the stopping epoch.

## Data and inference

The [split manifest](data/splits.json) lists 100,000 training, 5,000 validation and 5,000 test cases. Each JSON line starts its `sequence` with eight input objects. The remaining objects form the reference trace. Each problem permits one to three updates and may stop early. Training data were reconstructed with the original generator and seed 43. Test seed 20261219 identifies the original independent review set, previously used for comparisons after checkpoint selection. Prediction rows follow the original data order.

```bash
python demo.py
python -m simplex.evaluate runs/3.16m/best.pt --device cpu --split test --output work/test-316m
python -m simplex.evaluate runs/3.16m/best.pt --device cpu --split validation --output work/val-316m
python -m simplex.evaluate runs/3.16m/best.pt --device cpu --split validation --sample-seed 1001 --output work/sample-1001
```

The default demo generates test case 45. Alternatively pass a JSON array of eight input objects. Only the prompt and generated history influence decoding. Scoring starts after generation. Replace `3.16m` with `333k` or `1m` for the other checkpoints. The main results use greedy decoding. A sampling seed enables sampling of both slots and continuous values. Use a fresh output directory.

## Training and analysis

```bash
python train.py --size 333k --device cuda
python train.py --size 1m --device cuda
python train.py --size 3.16m --device cuda
```

Outputs default to `work/SIZE`. All three configurations use seed 46, effective batch size 64, 100 warmup steps and validation NLL for learning rate adjustment and early stopping. The 3.16M run resets the optimizer after epoch 33 and adjusts the schedule and stopping policy. To resume your own run use `python train.py --resume work/3.16m --device cuda`. This needs both last.pt and best.pt. The released best.pt supports inference. Use `--micro-batch 16` if memory is limited. Point evaluation at work for newly trained models.

```bash
python verify_report.py
python scaling/analyze.py
python control-3epochs/refit.py
```

These scripts replay traces and scores, analyze three selected sizes and test forecasts at five sizes, respectively. See [fixed-budget training](control-3epochs/) for parameters and commands.

[Solver](simplex/solver.py) · [Independent checker](simplex/checker.py) · [Dual-σ decoder](simplex/joint_mixed.py) · [Inference](simplex/evaluate.py) · [Scoring](simplex/scoring.py)
