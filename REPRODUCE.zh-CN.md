[English](REPRODUCE.md) · **简体中文**　|　[UniSigma](README.zh-CN.md)

# UniSigma 复现指南

从仓库根目录开始，建议使用 Python 3.12，输出写入 `work/` 下的新目录。单纯形和 QM9 使用独立环境。以下命令直接使用已有数据及权重，重新训练的入口单列在最后一节。

## 1. 只用标准库回放预测

```bash
python3 -B experiments/simplex/ablations/src/offline.py
python3 -B experiments/simplex/ablations/src/affine_decoder.py
```

第一条命令独立回放 15,000 条序列，预期输出 `passed_audit: true`，A、B、C 联合成功题数依次为 **142、0、205**。第二条命令复核[尺度消融](experiments/simplex/ablations/README.zh-CN.md)的固定几何反例。

## 2. 复算主实验

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r experiments/simplex/requirements.txt
python experiments/simplex/demo.py
python experiments/simplex/verify_report.py
python experiments/simplex/ablations/src/recheck.py --root . --out work/rescore
```

Windows PowerShell 使用 `.venv\Scripts\Activate.ps1` 激活环境。演示生成第 45 题。后两条命令分别核查划分并复算三档早停模型，以及从预测和原始计时重建[七张统计表](experiments/simplex/ablations/results/README.zh-CN.md)。如需单独重建参考轨迹，运行 `python experiments/simplex/data/generation/generate.py . --out work/splits`。

## 3. 从权重重新生成

回到根目录，保持环境已激活。

```bash
cd experiments/simplex
python -m simplex.evaluate runs/3.16m/best.pt --device cpu --split test --output work/test-316m
```

主实验在 5,000 题中答对 4,162 题，联合成功 3,109 题，对应新目录 `metrics.json` 中的 `free.thresholds["0.1"].both` 和 `free.joint`。固定三轮的 A/B/C 组请从根目录按[同题复测命令](experiments/simplex/ablations/README.zh-CN.md)运行。其他划分与随机采样见[单纯形说明](experiments/simplex/README.zh-CN.md)。

**可选的 31.6M 权重。** 仅这一档固定三轮权重按两个二进制分卷保存。在 `experiments/simplex/` 目录运行，首条命令只需执行一次，若已存在目标文件则停止。第二条命令评估合并后的权重。

```bash
python -c "from pathlib import Path; d=Path('control-3epochs/31.6m'); Path('work').mkdir(exist_ok=True); open('work/31.6m.pt','xb').write((d/'last.pt.part1').read_bytes()+(d/'last.pt.part2').read_bytes())"
python -m simplex.evaluate work/31.6m.pt --device cpu --split validation --output work/val-31.6m
```

## 4. 从头训练与规模分析

| 用途 | 入口 | 选模 |
| --- | --- | --- |
| 单纯形主实验 | [环境与训练](experiments/simplex/README.zh-CN.md) | 按验证 NLL 最低点，详见[训练策略](experiments/simplex/runs/README.zh-CN.md) |
| 三轮对照 | [共享、全离散与双 σ](experiments/simplex/baselines/README.zh-CN.md) | 第三轮，共 4,695 步 |
| 参数规模 | [三档早停](experiments/simplex/scaling/README.zh-CN.md) · [五档固定三轮](experiments/simplex/control-3epochs/README.zh-CN.md) | 只用验证集 |
| QM9 | [数据准备、训练与评估](experiments/qm9/README.zh-CN.md) | 第三轮，共 2,481 步 |

仓库已提供处理后的 QM9 划分。从原始文件重建需另备 SDF 与性质 CSV。单纯形测试集曾用于选模后的权重比较。每组仅用一个训练种子。设备、库版本和浮点顺序可能影响生成、早停与计时。回放已有预测只能复核归档结果，无法判断跨种子训练的波动。
