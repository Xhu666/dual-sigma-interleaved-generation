[English](README.md) · **简体中文**

![UniSigma · 离散与连续对象的统一建模](report/figures/unisigma.svg)

<div align="center">

[项目报告](task3-4/report.pdf)　·　[复现指南](REPRODUCE.zh-CN.md)　·　[模型代码](simplex/simplex/joint_mixed.py)　·　[下载 ZIP](https://github.com/Xhu666/UniSigma/archive/refs/heads/main.zip)

</div>

# UniSigma · 离散与连续对象的统一建模

在单纯形搜索中，模型预测一条反射指令后，还要给出反射点的二维坐标和对应的函数值。**一条指令、一个向量、一个标量，能否各占一个位置，由同一个自回归模型预测？**

UniSigma 将三类对象映射到同一向量空间，用一个 Transformer 处理历史，再用联合概率模型决定下一项是什么、取什么值。我们在 [Nelder–Mead 单纯形搜索](simplex/README.zh-CN.md)中检查每一步计算，并在 [QM9 分子建模](qm9/README.zh-CN.md)中检验同一方法能否处理分子符号和三维坐标。

## 从统一嵌入到联合解码

![333K 模型与注意力头内部的数值读取路径](report/figures/architecture.zh-CN.png)

*答辩第 11 页的 333K 模型。每层有 4 个注意力头，每头把 24 维的 V 和原始嵌入的 24 维分片拼接。图中展示单一条件尺度，双 σ 解码器进一步把它拆成槽位尺度和数值尺度。*

以测试集第 45 题为例，模型生成的反射步骤如下。表中数值保留四位小数，模型直接读写连续值。

| 连续三个输出位置 | 指令 | 二维坐标 | 函数值 |
| --- | --- | --- | --- |
| 生成对象 | `REFLECT` | `(0.4797, 0.7711)` | `0.4872` |
| 在嵌入空间中的表示 | 一个离散点 | 仿射平面上的一点 | 仿射直线上的一点 |

1. **统一嵌入。** [编码器](simplex/simplex/joint_mixed.py)为离散符号查表，用仿射映射表示标量和向量。每个对象对应一个向量，保留其原有维度信息。
2. **联合解码。** [Transformer](simplex/simplex/model.py) 根据历史产生查询向量。解码器在离散点上计算高斯核值，在直线和平面上对核积分，再一起归一化，得到 10 个符号、标量槽和二维点槽的选择概率。
3. **双 σ 分工。** 槽位尺度 $\sigma_s$ 控制候选对象的概率，数值尺度 $\sigma_v$ 描述选定连续槽位后的条件不确定性。[贪心解码](simplex/simplex/evaluate.py)回写条件均值，随机解码从条件分布采样。生成的对象再进入下一步预测。

[联合似然与梯度推导](report/task3-theory.zh-CN.md) · [十二候选反例](task3-4/writing/task3/task3.pdf) · [复制参数与尺度干预](task3-4/results/checks.json)

## 快速体验

在仓库根目录运行。第一条命令只用 Python 标准库，回放三组已保存的预测。第二组命令在独立环境中加载 3.16M 权重，用 CPU 生成第 45 题的完整轨迹。

```bash
python3 -B task3-4/src/offline.py
```

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r simplex/requirements.txt
python simplex/demo.py
```

建议使用 Python 3.12。演示只读取前 8 个输入对象，生成结束后才调用参考求解器评分。可在输出中查看 `sequence`、`replay_error` 和 `joint`。[复现指南](REPRODUCE.zh-CN.md)分别列出从预测复算、从权重生成和从头训练的步骤。

## 实验结果

### 模型能否完整求解单纯形问题？

每题最多执行 1–3 轮单纯形更新。答案正确要求返回点的欧氏误差和函数值的绝对误差均小于 0.1。**联合成功**还要求整条轨迹通过[独立回放检查](simplex/simplex/checker.py)。三档模型均按验证集联合负对数似然选模，在同一批 5,000 道测试题上贪心解码。

| 早停模型 | 选中轮次 | 答案正确 | 联合成功 | 联合成功题数 |
| --- | ---: | ---: | ---: | --- |
| [333K](simplex/runs/333k/) | 29 | 70.80% | 42.48% | [2,124 / 5,000](simplex/runs/333k/test/metrics.json) |
| [1M](simplex/runs/1m/) | 41 | 80.28% | 55.82% | [2,791 / 5,000](simplex/runs/1m/test/metrics.json) |
| [3.16M](simplex/runs/3.16m/) | 38 | **83.24%** | **62.18%** | [3,109 / 5,000](simplex/runs/3.16m/test/metrics.json) |

3.16M 模型答对了 4,162 题，其中 1,053 题的中间过程未通过检查。第 439 题是[报告](task3-4/report.pdf)中的一个例子。三档模型的[训练与早停策略](simplex/runs/README.zh-CN.md)有差异，测试题也曾用于选模后的权重比较。

### 分开两个 σ 有什么影响？

固定约 1M 参数、训练 3 轮、4,695 次更新，在相同的 5,000 道题上比较。共享 σ 与双 σ 使用相同主干。五位小数全离散方案还改变了编码、序列长度和网络配置，作为整体方案对照。

| 固定三轮模型 | 答案正确率 | 联合成功率 | 联合成功题数 |
| --- | ---: | ---: | ---: |
| [A · 共享 σ](task3-4/outputs/A/) | 27.18% | 2.84% | 142 |
| [B · 五位小数全离散](task3-4/outputs/B/) | 2.20% | 0.00% | 0 |
| [C · 双 σ](task3-4/outputs/C/) | 30.02% | **4.10%** | **205** |

双 σ 比共享 σ 净多通过 63 题，增幅为 **1.26 个百分点**，其中 62 题来自只需一步更新的题目。[按题配对的 95% 区间](task3-4/results/paired_abc.csv)为 0.66 至 1.86 个百分点。每组只有一个训练种子，区间只反映题目抽样波动。[分步分析](task3-4/results/steps_abc.csv) · [完整对照](task3-4/README.zh-CN.md)

### 补充实验

- **参数规模。** [三档早停拟合](simplex/scaling/README.zh-CN.md)给出 10M 外推。[固定训练三轮的五档实验](simplex/control-3epochs/README.zh-CN.md)检验了对 3.16M 和 31.6M 的预测，31.6M 的验证联合成功率比预测低 11.45 个百分点。
- **QM9 分子建模。** 六组约 333K 参数的模型在 QM9 上分别从头训练三轮。双 σ、共享 σ、本地 UniGenX 对照的联合通过率分别为 7.89%、7.38%、4.39%。这里检查布局、SMILES 合法性和原子间距，不能据此判断化学稳定性。[指标与结果](qm9/README.zh-CN.md)

## 仓库导览

| 目录 | 从这里开始 |
| --- | --- |
| [simplex/](simplex/README.zh-CN.md) | [数据划分](simplex/data/splits.json) · [参考求解器](simplex/simplex/solver.py) · [模型实现](simplex/simplex/) · [训练](simplex/train.py) · [评分](simplex/simplex/scoring.py) |
| [simplex/runs/](simplex/runs/README.zh-CN.md) | 三档早停模型的权重、日志、验证与测试预测 |
| [simplex/task4/](simplex/task4/README.zh-CN.md) | 固定三轮的共享 σ 和全离散基线。对应双 σ 权重在 [control-3epochs/](simplex/control-3epochs/README.zh-CN.md) |
| [task3-4/](task3-4/README.zh-CN.md) | [数学检验](task3-4/src/) · [同题测试配置](task3-4/configs/experiments.json) · [逐题预测](task3-4/outputs/) · [结果表与字段](task3-4/results/README.zh-CN.md) |
| [qm9/](qm9/README.zh-CN.md) | [分子数据](qm9/data/) · [六组模型](qm9/runs/) · [配对分析](qm9/comparison.json) |
| [report/](report/) | [任务一、二原稿](report/report.pdf) · [Word](report/report.docx) · [文献](report/task3-references.bib) |

**课程材料**　[四项任务合并报告](task3-4/report.pdf) · [Overleaf 工程](task3-4/writing/Overleaf.zip) · [答辩讲稿](task3-4/defense/逐页讲稿.zh-CN.md) · [问答](task3-4/defense/答辩问答.zh-CN.md) · [交付清单](TASKS.zh-CN.md) · [AI 辅助记录](ai_usage.zh-CN.md)

**专题文档**　[复测约定](task3-4/protocol.zh-CN.md) · [数据字典](task3-4/results/README.zh-CN.md) · [验证集配对报告](simplex/task4/report.zh-CN.md) · [共享 σ](simplex/task4/shared/README.zh-CN.md) · [首错分析](simplex/task4/sigma/README.zh-CN.md) · [333K 离散基线](simplex/task4/discrete-5dp/333k/report.zh-CN.md) · [1M 离散基线](simplex/task4/discrete-5dp/1m/report.zh-CN.md) · [报告合并](task3-4/writing/integrate/README.zh-CN.md)
