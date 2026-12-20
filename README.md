# 单纯形搜索中的异构思维链生成

[阅读报告 PDF](report/report.pdf) · [可编辑 Word](report/report.docx) · [报告插图](report/figures/) · [AI 辅助记录](ai_usage.md) · [下载整个仓库 ZIP](https://github.com/Xhu666/dual-sigma-interleaved-generation/archive/refs/heads/main.zip)

**[任务三、任务四待办清单](TASKS.md)**　任务三完成数学论证与算法改动，任务四完成三组对照、统一评测和失败分析。清单列出了可复用的代码、仍缺的实验材料和交付表格。

**[任务三文献与理论分析](report/task3-theory.md)**　从七篇论文出发，推导槽位概率和双 σ 损失，用可手算的例子解释梯度抵消，并逐项对应实现与实验指标。[下载 BibTeX](https://raw.githubusercontent.com/Xhu666/dual-sigma-interleaved-generation/main/report/task3-references.bib)

**[任务四基线代码、权重与实验记录](simplex/task4/)**　单 σ、五位小数全离散、双 σ 在 333K 和 1M 均有三轮对照，10M 另有单、双 σ 对照。八组都使用单纯形 K 为 1–3 的题目。[已有结果](simplex/task4/results.csv)来自验证集。

**任务一**将 Nelder–Mead 单纯形搜索写成离散指令、连续标量和二维点交错的序列，提供参考求解器与独立轨迹检查器。**任务二**用双 σ 自回归模型自主决定下一项的类型和数值。一个 σ 参与候选对象打分，另一个 σ 控制给定类型后的连续值分布。模型只看题目的前 8 个对象和自己已生成的历史，支持贪心解码与随机采样。

3.16M 模型在 5,000 道测试题中答对 **4,162 道（83.24%）**，其中 **3,109 道（62.18%）** 同时通过完整的求解链检查。报告用测试集第 45 题展示完整生成过程，第 439 题展示答案正确但中间计算超出容差的情况。

## 材料索引

| 内容 | 文件和说明 |
|---|---|
| 任务一 · 数据与求解 | [训练集](simplex/data/short-train.jsonl) · [验证集](simplex/data/short-validation.jsonl) · [测试集](simplex/data/short-test.jsonl) · [划分清单](simplex/data/splits.json) · [求解器](simplex/simplex/solver.py) · [检查器](simplex/simplex/checker.py) |
| 任务二 · 模型与推理 | [环境与命令](simplex/) · [解码器](simplex/simplex/joint_mixed.py) · [训练](simplex/train.py) · [生成](simplex/simplex/evaluate.py) · [评分](simplex/simplex/scoring.py) |
| 三档主实验 | [训练记录总表](simplex/runs/) · [333K](simplex/runs/333k/) · [1M](simplex/runs/1m/) · [3.16M](simplex/runs/3.16m/) |
| 参数规模与预测 | [三档早停模型的拟合与区间](simplex/scaling/) · [固定三轮训练的五点检验](simplex/control-3epochs/) |
| 跨任务泛化性检验 | [QM9 实验与 UniGenX 对照](qm9/) · [数据划分](qm9/data/) · [六组权重和逐分子记录](qm9/runs/) · [配对比较](qm9/comparison.json) |

## 数据与主实验结果

更新预算统一为 1–3 轮。训练集按原始生成器和种子 43 重建，共 100,000 题。验证集为种子 44 的 5,000 题，用于学习率调度、早停和选模。测试集沿用种子 20261219 的 5,000 道独立复核题，保持原始顺序。该批题曾用于选模后的权重比较，随后指定为测试集。归档记录中的 `fresh` 与此处的 `test` 指同一批题。

| 模型 | 最佳轮次 | 验证联合成功率 | 测试答案正确率 | 测试整链合法且答案正确 |
|---|---:|---:|---:|---:|
| 333K | 29 | 41.66% | 70.80% | 42.48% |
| 1M | 41 | 54.36% | 80.28% | 55.82% |
| 3.16M | 38 | 61.22% | 83.24% | 62.18% |

主表采用贪心解码。三档目录都包括选中权重、配置、训练日志、逐轮统计，以及验证集和测试集的每题输出与评分。3.16M 另含第 33 轮权重及续训配置。三个规模的训练策略有差异，详见[训练记录](simplex/runs/)。

## 两项补充实验

**规模拟合。** 三档早停模型的联合成功率随参数量增加而提高。三点恰好能确定含三个自由参数的饱和幂律，10M 结果为外推。另一组实验把训练固定在 3 个 epoch，用 333K、1M 和 10M 预测 3.16M 与 31.6M，再用五个实测点重拟合。31.6M 的联合成功率比预测低 11.45 个百分点。两套结果按各自的训练条件单列。

**QM9 泛化性检验。** 六组约 333K 参数的模型在 QM9 上分别从头训练 3 个 epoch，自主交错生成 SMILES 和 XYZ。双 σ 模型与本地 UniGenX 交错基线的联合通过率分别为 7.89% 和 4.39%。这项实验检验建模方法在另一类任务上的适用性，未使用官方权重，也未将单纯形权重直接迁移到分子任务。指标定义及限制见 [QM9 说明](qm9/)。

## 使用方法

从 ZIP 解压后进入仓库根目录，按 [单纯形环境说明](simplex/) 建立独立 Python 环境并安装依赖。已有权重可以直接用于单题演示。

```bash
cd simplex
python demo.py
```

批量评估、随机采样、从头训练和统计复算的命令在 [simplex/README.md](simplex/README.md)。QM9 使用单独的依赖与[运行说明](qm9/README.md)。大文件可通过首页的 ZIP 链接整体下载。

表中数字来自已完成的研究记录。发布时整理了代码路径和命令，未在新环境重新运行或验证，硬件和软件版本差异可能影响生成结果。
