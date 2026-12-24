[English](README.md) · **简体中文**　|　[UniSigma](../../../README.zh-CN.md)

# 单纯形同预算对照

**这里的八个模型都在迭代预算 K 为 1、2、3 的同一批短题上训练。** 333K、1M 各有 A、B、C 三组，其中 1M 已完成[三组同题测试](../ablations/README.zh-CN.md)。10M 只有 A、C，可补充研究 σ 拆分的影响。

[三组结果与用时](report.zh-CN.md) · [六组原始计数 CSV](results.csv) · [配对统计 JSON](comparison.json) · [单 σ 三档规模](shared/README.zh-CN.md) · [单、双 σ 对照与首错位置](sigma/README.zh-CN.md) · [双尺度推导](../../../docs/theory.zh-CN.md)

## 文件与数据划分

| 组别 | 333K 权重 | 1M 权重 | 10M 权重 | 代码 |
|---|---|---|---|---|
| A 单 σ | [第 3 轮](shared/333k/last.pt) | [第 3 轮](shared/1m/last.pt) | [第 3 轮](shared/10m/last.pt) | [MixedDecoder](../simplex/joint_mixed.py#L19) · [训练](../train_fixed.py) · [评估](../simplex/evaluate.py) |
| B 五位小数纯离散 | [第 3 轮](discrete-5dp/333k/epoch-3.pt) | [第 3 轮](discrete-5dp/1m/epoch-3.pt) | 无 | [编码、模型和训练](../simplex/simplex_discrete.py) · [评估](../simplex/evaluate_discrete.py) |
| C 双 σ | [第 3 轮](../control-3epochs/333k/last.pt) | [第 3 轮](../control-3epochs/1m/last.pt) | [第 3 轮](../control-3epochs/10m/last.pt) | [SplitSigmaDecoder](../simplex/joint_mixed.py#L72) · [训练](../train_fixed.py) · [评估](../simplex/evaluate.py) |

每个权重所在目录都包含 `config.json`、`train.jsonl`、`validation/metrics.json` 和 `validation/predictions.jsonl`，可按行号与验证题对应。A 组的 `last.pt` 是第三轮权重。B 组还保留第 1、2 轮权重、运行日志、内存记录、[333K 舍入检查](discrete-5dp/333k/precision.json)以及 [333K](discrete-5dp/333k/report.zh-CN.md) 和 [1M](discrete-5dp/1m/report.zh-CN.md) 的首次决策分析。历史对照中的 `mixed`、`shared` 和“联合仿射”均指 A 组。

| 用途 | 样本数 | 数据种子 | 本次归档内容 |
|---|---:|---:|---|
| [训练](../data/short-train.jsonl) | 100,000 | 43 | 同一题序和原始精度参考轨迹。每题独立均匀抽取 K。 |
| [验证](../data/short-validation.jsonl) | 5,000 | 44 | 下表、图和逐题预测均来自这批题。 |
| [测试](../data/short-test.jsonl) | 5,000 | 20261219 | 沿用原独立复核题。[1M 三组测试表](../ablations/results/summary_abc.csv)及[逐题输出](../ablations/outputs/)单独归档。 |

K 限制每题最多执行几轮单纯形更新。达到停止阈值时可以提前返回，[验证题](short-validation-summary.json)实际更新 0、1、2、3 次的数量分别为 164、1,731、1,584、1,521。**训练轮数**另计，八组都是 3 个 epoch，每轮 1,565 次梯度更新。详见[数据划分清单](../data/splits.json)。

## 第三轮权重在验证集上的结果

每行均为 5,000 题贪心自由生成。点击组别可进入相应运行目录。

| 组别 | 参数量 | 可解析 | 答案正确 | 整链合法 | 联合成功 | 训练秒数 | 生成评估秒数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [A · 333K](shared/333k/) | 333,871 | 96.08% | 8.52% | 0.68% | 0.46% | 84.69 | 4.90 |
| [B · 333K](discrete-5dp/333k/) | 333,589 | 99.94% | 1.96% | 0.00% | 0.00% | 755.75 | 28.13 |
| [C · 333K](../control-3epochs/333k/) | 333,968 | 99.84% | 7.98% | 0.26% | 0.22% | 82.82 | 4.59 |
| [A · 1M](shared/1m/) | 999,896 | 93.86% | 26.34% | 3.30% | 2.82% | 141.91 | 4.91 |
| [B · 1M](discrete-5dp/1m/) | 999,743 | 99.76% | 1.88% | 0.00% | 0.00% | 1,113.17 | 61.83 |
| [C · 1M](../control-3epochs/1m/) | 1,000,057 | 100.00% | 30.48% | 5.26% | 4.26% | 117.52 | 5.08 |

![三组模型在 333K 和 1M 规模下的验证结果](scaling.png)

**评分。** 三组都只接收题目前 8 个对象。B 将浮点数格式化为五位小数，K 保持整数，操作名各占一个 token。输出按字符还原成对象后，使用同一[评分器](../simplex/scoring.py)和原精度参考答案。答案正确要求可解析，返回点欧氏误差与返回值绝对误差均小于 0.1。整链合法还要按指令、类型、终止位置及数值回放检查。联合成功要求两项都通过，解析失败计入分母。逐题字段 `first_layout_error` 与 `replay_error` 可用于失败分析。

**数据口径。** `metrics.json` 中 `free` 保存自主生成结果，`thresholds["0.1"].both` 为答对题数，`legal` 和 `joint` 分别为整链合法和联合成功题数。连续误差见 `point_error`、`value_error` 的 `count` 与 `mean`。真实前缀下的 `teacher_forced` 单独用于诊断。B 按 token 计交叉熵，A、C 按对象计联合负对数似然，三组优先比较共同的任务指标。

**训练条件。** 模型种子 46，有效批量 64，AdamW，预热 100 步到 0.0003 后余弦衰减到 0.00003。原设备为 Apple M5，PyTorch 2.13.0，MPS FP32。训练秒数取第 4,695 步累计值，生成评估包含解码、回放评分和写盘。B 的序列更长，编码、读出和前馈宽度也不同。A、C 同档主干相同，C 多一个尺度读出。各组都只训练一个种子。

## 使用已有权重

按[环境说明](../README.zh-CN.md)准备依赖，以下命令都从仓库的 `experiments/simplex/` 目录执行。只查历史结果时直接阅读上表和记录即可。若要重新生成测试结果，可加载现有权重，无需训练。以 1M 为例，输出到三个新目录。

```bash
python -m simplex.evaluate baselines/shared/1m/last.pt --split test --device mps --output work/test-1m-A
python -m simplex.evaluate_discrete baselines/discrete-5dp/1m/epoch-3.pt --split test --device mps --output work/test-1m-B
python -m simplex.evaluate control-3epochs/1m/last.pt --split test --device mps --output work/test-1m-C
```

将 `1m` 改成 `333k` 可换到另一档。设备可改为 `cpu` 或 `cuda`。如需在原验证题上生成，选择 `--split validation` 并换用新目录。三组正式比较应保持相同设备、数据划分及计时范围。[早停主实验](../runs/README.zh-CN.md)的训练时长与选模方式不同，单独列出。

## 从归档复算或重新训练

以下为可选命令。先用已保存的逐题输出和日志复算统计，结果写入 `work/baselines/`。其中 `baselines.compare` 对应上述六组，`baselines.sigma` 比较含 10M 的单、双 σ。

```bash
python -m baselines.compare
python -m baselines.shared.analyze
python -m baselines.sigma.analyze
python -m baselines.sigma.prefix
python -m baselines.sigma.iterations
```

如需刷新图表，完成上述统计后运行 `python -m baselines.plot`、`python -m baselines.shared.plot`、`python -m baselines.sigma.plot` 和 `python -m baselines.sigma.prefix_plot`。系统需安装 `rsvg-convert`。仓库已提供原图。

从头训练的示例使用相同的 1M 配置。A、C 训练后自动在验证集评估，B 每轮保存权重，评估另行调用。

```bash
python train_fixed.py 1m --shared --device mps
python -m simplex.simplex_discrete 1m --device mps
python train_fixed.py 1m --device mps
python -m simplex.evaluate_discrete work/discrete-5dp/1m/epoch-3.pt --split validation --device mps --output work/discrete-5dp/1m/validation
```

本目录使用原始权重和历史结果。公开版本把日志中的本机路径改为仓库路径，合并了 A、C 相同的训练循环，并为评估入口补充设备与划分选项。B 按原种子重建训练题，A、C 读取仓库中的同一批题。本次整理未重跑训练、生成或统计，也未在新环境验证这些命令。
