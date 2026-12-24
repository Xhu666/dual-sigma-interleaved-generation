[English](README.md) · **简体中文**　|　[UniSigma](../README.zh-CN.md)

# 任务三与任务四 · 双 σ 的数学论证与同题测试

[四项任务合并报告](report.pdf) · [任务三独立报告](writing/task3/task3.pdf) · [答辩展示](defense/答辩展示.pdf) · [逐页讲稿](defense/逐页讲稿.zh-CN.md) · [答辩问答](defense/答辩问答.zh-CN.md) · [讲稿与问答 PDF](defense/讲稿与问答.pdf)

本目录同步自组员 [xxzzmmsasr/dual-sigma-simplex 的 167fb43](https://github.com/xxzzmmsasr/dual-sigma-simplex/tree/167fb43fdc49c57c70498621a5d9a1fce0b9e736)。实验沿用[本项目 397a556](https://github.com/Xhu666/UniSigma/tree/397a556db8a7febe79e03d2b9d8937873bc4d061) 的代码、数据及第三轮权重。复算直接读取 [simplex/](../simplex/README.zh-CN.md)，无需再下载原项目。分工及证据范围见 [AI 辅助记录](ai_usage.zh-CN.md)。

## 任务三 · 共享尺度限制了什么

[原推导](../report/task3-theory.zh-CN.md)说明槽位损失和数值损失的梯度可能抵消。合并报告第 8–13 页把这一构造扩展到十个指令、一个标量槽和一个二维点槽。固定查询与几何表示，在这个例子中把两个尺度分开后，最优单步负对数似然从 2.609907 降至 1.798085。该差值仅适用于这个构造。

| 问题 | 实测结果 | 核验材料 |
|---|---|---|
| 解析解是否符合项目解码器？ | 共享最优点的两项梯度为 −0.75 和 +0.75，最优损失差为 0.811821 nat。 | [独立实现](src/affine_decoder.py) · [真实解码器](src/counterexample.py) · [结果](results/counterexample.json) |
| 复制共享尺度头能否恢复原分布？ | 97,804 个有效位置的概率、均值、尺度及损失最大绝对差均为 0。 | [验证脚本](src/verify.py) · [记录](results/checks.json) |
| 仅将数值 σ 加倍会怎样？ | 数值似然改变，5,000 对贪心轨迹逐项相同。贪心解码回写条件均值。 | [事前约定](protocol.zh-CN.md) · [记录](results/checks.json) |
| 实际梯度抵消有多常见？ | 60,622 个数值位置中有 6,130 个梯度异号，224 个抵消程度至少为 50%。这项局部诊断无法确定整链提升的原因。 | [梯度统计](results/checks.json) |

## 任务四 · 1M 固定三轮测试

[统一结果表](results/summary_abc.csv) · [字段说明](results/README.zh-CN.md) · [实验配置](configs/experiments.json) · [配对区间](results/paired_abc.csv) · [按实际步数](results/steps_abc.csv) · [按搜索分支](results/branches_abc.csv)

三组均用训练种子 46，完成 4,695 次更新，从相同的 8 个输入对象开始，在 CPU 上贪心生成。分母为全部 [5,000 道测试题](../simplex/data/short-test.jsonl)，解析失败计失败。联合成功要求答案正确且整链合法。点击组别查看逐题预测。

| 组别 | 可解析率 | 答案正确率 | 整链合法率 | 联合成功 |
|---|---:|---:|---:|---:|
| [A 共享 σ](outputs/A/predictions.jsonl) | 94.74% | 27.18% | 3.20% | 142（2.84%） |
| [B 全离散，五位小数](outputs/B/predictions.jsonl) | 99.84% | 2.20% | 0.00% | 0（0.00%） |
| [C 双 σ](outputs/C/predictions.jsonl) | 99.96% | 30.02% | 4.84% | 205（4.10%） |

A、C 只改变尺度共享方式。仅 C 成功 147 题，仅 A 成功 84 题，净增 63 题，其中 62 题来自一步题。联合成功率差为 +1.26 个百分点，[按题配对的 95% 区间](results/paired.json)为 [0.66, 1.86] 个百分点。每组只有一个训练种子，区间仅反映题目抽样波动。这批题曾用于选模后复核。B 同时改变表示、序列长度和网络配置，只用于整体方案比较。

[固定三轮验证结果和权重](../simplex/task4/README.zh-CN.md)与[早停主实验](../simplex/runs/README.zh-CN.md)分别归档。任务二 3.16M 主模型的 62.18% 来自第 38 轮，不能用于估计拆分 σ 的单因素收益。

## 复算

以下命令从本仓库根目录运行。使用 Python 3.11 或更高版本。前两条仅依赖标准库，依次回放三组共 15,000 条已解码序列、复核十二候选反例。

```sh
python -B task3-4/src/offline.py
python -B task3-4/src/affine_decoder.py
```

按[项目环境说明](../simplex/README.zh-CN.md)准备依赖后，可调用原解码器核对反例，并用原评分器复算七张 CSV。复算读取已保存的预测和计时，不执行训练。输出目录请使用新路径。

```sh
python -B task3-4/src/counterexample.py --root simplex
python -B task3-4/src/recheck.py --root . --out work/task34-rescore
```

如需从权重重新生成，先运行 A、C 及机制检验，再在同一目录补 B。第二条会复用目录中已有的 B 组预测。

```sh
python -B task3-4/src/reproduce.py --root . --out work/task34-rerun
python -B task3-4/src/compare_abc.py --root . --ac work/task34-rerun --out work/task34-rerun
```

## 报告编辑

[合并稿源码](writing/latex/)用 XeLaTeX 编译 main.tex 两次，也可直接导入 [Overleaf 工程](writing/Overleaf.zip)。前七页来自任务一、二的 PDF，后八页由 main.tex 和 part4.tex 排版。另附[任务三源码](writing/task3/)、[独立插入其他文稿的版本](writing/integrate/README.zh-CN.md)和[等高线绘图脚本](writing/figure.py)。

重绘等高线图需额外安装 `contourpy` 与 `reportlab`。
