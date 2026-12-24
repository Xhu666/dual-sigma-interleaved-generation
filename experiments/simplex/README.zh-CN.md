[English](README.md) · **简体中文**　|　[UniSigma](../../README.zh-CN.md)

# 单纯形任务与双 σ 模型

[基线对照](baselines/README.zh-CN.md)已提供共享 σ、五位小数纯离散和双 σ 的固定三轮权重、配置、历史验证记录和使用命令。1M 的[同题测试与复算](ablations/README.zh-CN.md)单独归档。

下面命令从仓库的 `experiments/simplex/` 目录执行。已有训练数据、权重和逐题结果可直接使用。阅读结果可从[三档训练记录](runs/README.zh-CN.md)、[早停模型的规模拟合](scaling/README.zh-CN.md)和[固定三轮训练的预测检验](control-3epochs/README.zh-CN.md)开始。

## 环境

建议用独立的 Python 3.11 或 3.12 虚拟环境。CPU 演示及常规依赖可按以下方式安装。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
```

Windows PowerShell 的激活命令为 `.\.venv\Scripts\Activate.ps1`。使用 NVIDIA GPU 时，在安装上述依赖前先在虚拟环境中安装适配显卡驱动的 PyTorch CUDA 版本。[原 CUDA 训练环境](installed.txt)记录了 torch 2.13.0+cu126 和全部已安装包。固定三轮的规模实验使用 MPS。不同框架、设备、浮点计算顺序和随机数实现会影响轨迹，尤其可能改变早停轮次。

## 数据与推理

[数据划分](data/splits.json)对应训练、验证、测试各 100,000、5,000、5,000 题。每行 JSON 的 `sequence` 前 8 个对象为输入，其余为参考求解轨迹。每题预算为 1 至 3 轮，实际轮数可因提前达到阈值而更少。训练集按原生成器、样本数和种子 43 重建。测试集沿用种子 20261219 的独立复核题，之前已用于选模后的权重比较。数据文件按原顺序读取，逐题预测与相应数据逐行对应。

```bash
python demo.py
python -m simplex.evaluate runs/3.16m/best.pt --device cpu --split test --output work/test-316m
python -m simplex.evaluate runs/3.16m/best.pt --device cpu --split validation --output work/val-316m
python -m simplex.evaluate runs/3.16m/best.pt --device cpu --split validation --sample-seed 1001 --output work/sample-1001
```

演示默认生成测试集第 45 题的完整序列，也可传入一个包含 8 个输入对象的 JSON 数组。解码时只读取输入和自身已生成的对象，结束后才调用评分程序。更换权重目录为 `333k` 或 `1m` 可评估其余两档。主结果采用贪心解码，指定采样种子会同时采样槽位和连续值。输出目录使用新路径。

## 训练与复算

```bash
python train.py --size 333k --device cuda
python train.py --size 1m --device cuda
python train.py --size 3.16m --device cuda
```

默认输出到 `work/规模`。三档模型使用种子 46、有效批量 64、预热 100 步，按验证 NLL 自适应降学习率和早停。3.16M 训练时按归档记录在第 33 轮后重置优化器并调整调度和早停策略。中断后可用 `python train.py --resume work/3.16m --device cuda` 恢复自行训练的目录，需同时有 last.pt 和 best.pt。发布的 best.pt 用于推理。显存不足可指定 `--micro-batch 16`。评估新权重时将示例中的 runs 改为 work。

```bash
python verify_report.py
python scaling/analyze.py
python control-3epochs/refit.py
```

以上三个入口分别用于复算报告中的轨迹及评分、三点规模分析和五点预测检验。固定三轮训练的参数与入口详见[对照说明](control-3epochs/README.zh-CN.md)。[求解器](simplex/solver.py)、[独立检查器](simplex/checker.py)、[双 σ 解码器](simplex/joint_mixed.py)、[推理](simplex/evaluate.py)和[评分](simplex/scoring.py)均保存在同一目录。
