[English](README.md) · **简体中文**　|　[UniSigma](../README.zh-CN.md) · [复现指南](../REPRODUCE.zh-CN.md)

# UniSigma 研究索引

UniSigma 在同一嵌入空间中统一建模离散符号和连续对象。[单纯形搜索](../experiments/simplex/README.zh-CN.md)可以逐步回放模型的数值计算和分支决策。[QM9 实验](../experiments/qm9/README.zh-CN.md)进一步考察同一方法能否处理分子符号和三维坐标。

## 模型与理论

| 研究问题 | 推导与实现 |
| --- | --- |
| 符号、标量和二维点如何共享一个输出分布？ | [仿射子空间积分](theory.zh-CN.md) · [标量嵌入](../experiments/simplex/simplex/joint_scalar.py) · [联合解码器](../experiments/simplex/simplex/joint_mixed.py) |
| 注意力如何读取原始输入？ | [架构图](figures/architecture.zh-CN.png) · [注意力模块](../experiments/simplex/simplex/model.py) |
| 共享尺度何时会限制拟合？ | [等距反例](../experiments/simplex/ablations/src/counterexample.py) · [解析最优值与数值解](../experiments/simplex/ablations/results/counterexample.json) |
| 单独改变数值尺度会影响什么？ | [干预方案](../experiments/simplex/ablations/protocol.zh-CN.md) · [检验代码](../experiments/simplex/ablations/src/verify.py) · [实测记录](../experiments/simplex/ablations/results/checks.json) |

## 实验与证据

| 研究方向 | 实验口径 | 入口 |
| --- | --- | --- |
| Nelder–Mead 单纯形搜索 | 按验证集联合负对数似然最低点选模，分别检查答案和整条轨迹。 | [数据与划分](../experiments/simplex/data/) · [求解器](../experiments/simplex/simplex/solver.py) · [检查器](../experiments/simplex/simplex/checker.py) · [权重](../experiments/simplex/runs/README.zh-CN.md) |
| 参数规模 | 分开报告早停模型的拟合与固定训练预算下的预测检验。 | [三档早停模型](../experiments/simplex/scaling/README.zh-CN.md) · [五档固定三轮模型](../experiments/simplex/control-3epochs/README.zh-CN.md) |
| 基线对照 | 在验证集上比较共享 σ、双 σ 与五位小数全离散方案。 | [训练配置](../experiments/simplex/baselines/README.zh-CN.md) · [准确率与耗时](../experiments/simplex/baselines/report.zh-CN.md) · [首错分析](../experiments/simplex/baselines/sigma/README.zh-CN.md) |
| 尺度消融 | 在同一批 5,000 道测试题上比较 1M 模型第三轮权重。仅共享 σ 与双 σ 的对照能单独检验尺度拆分。 | [研究设计](../experiments/simplex/ablations/README.zh-CN.md) · [逐题预测](../experiments/simplex/ablations/outputs/) · [结果与字段](../experiments/simplex/ablations/results/README.zh-CN.md) |
| QM9 分子建模 | 六组模型在同一数据划分上分别从头训练。 | [实验方法](../experiments/qm9/README.zh-CN.md) · [模型权重](../experiments/qm9/runs/) · [配对比较](../experiments/qm9/comparison.json) |

单纯形测试集曾用于选模后的权重比较。每组实验使用一个训练种子，配对区间仅反映样本抽样波动。

## 研究资料

[论文与源码](../paper/README.zh-CN.md) · [参考文献](references.bib) · [AI 辅助记录](ai_usage.zh-CN.md) · [消融研究分工](../experiments/simplex/ablations/ai_usage.zh-CN.md)
