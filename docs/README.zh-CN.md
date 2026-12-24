[English](TASKS.md) · **简体中文**　|　[UniSigma](README.zh-CN.md)

# 任务三、任务四交付清单

依据《异构模态生成与思维链建模》任务书第 14–18 页及讲者备注整理。[合并报告](task3-4/report.pdf)第 1–7 页为任务一、二，第 8–13 页为任务三，第 14–15 页为任务四。任务三的 A、C 比较同时用于任务四的单因素消融。

## 任务三 · 数学分析与算法改动

- [x] **概率和损失。** [文献与原始推导](report/task3-theory.zh-CN.md)及[独立报告](task3-4/writing/task3/task3.pdf)给出混合测度、仿射积分、条件高斯和联合负对数似然，注明归一化、维度和掩码。
- [x] **数学论证。** [十二候选反例](task3-4/src/counterexample.py)在固定查询和几何表示时给出共享与双尺度的全局最优单步损失差。[数值核验](task3-4/results/counterexample.json)同时调用两个实际解码器。
- [x] **实现与机制。** 对照[解码器](simplex/simplex/joint_mixed.py)和[生成回写](simplex/simplex/evaluate.py)，用[验证脚本](task3-4/src/verify.py)检查参数复制、数值尺度倍增和梯度抵消。[检验记录](task3-4/results/checks.json)中有 224 个数值位置的抵消程度达到 50%，无法据此认定性能提升的原因。
- [x] **预测与比较。** 在已知历史验证结果后写下[复测预测](task3-4/protocol.zh-CN.md)，预期 C 的联合成功率高于 A。[同题比较](task3-4/results/paired.json)实测提高 1.26 个百分点，按题配对的 95% 区间为 0.66 至 1.86 个百分点。每组仅一个训练种子。

## 任务四 · 同题评测与失败分析

- [x] **数据与预算。** 复用[三组权重及验证记录](simplex/task4/README.zh-CN.md)。[1M 配置](task3-4/configs/experiments.json)均训练 3 轮、4,695 次更新，训练种子为 46。[测试集](simplex/data/splits.json)为种子 20261219 的 5,000 道原独立复核题，此前用于选模后比较。
- [x] **统一自由生成。** 三组均在 CPU 上从前 8 个对象开始贪心生成，保留[逐题输出](task3-4/outputs/)。[原评分器](simplex/simplex/scoring.py)要求返回点欧氏误差与返回值绝对误差均小于 0.1。联合成功要求答案正确且整链合法，解析失败计入分母。
- [x] **统一结果与成本。** [完整 CSV](task3-4/results/summary_abc.csv)记录用时、序列长度与各项计数。[字段定义](task3-4/results/README.zh-CN.md)区分 MPS 训练与 CPU 生成评测。B 的输入、序列长度、读出及前馈宽度均有变化，仅作整体方案比较。

| 设置 | 可解析率 | 答案正确率 | 整链合法率 | 联合成功率 | 点 / 值平均误差（可解析题数） | 训练 / 生成评测秒数 |
|---|---:|---:|---:|---:|---:|---:|
| A 共享 σ | 94.74% | 27.18% | 3.20% | 2.84% | 0.27003 / 0.17821（4,737） | 141.91 / 8.18 |
| B 五位小数全离散 | 99.84% | 2.20% | 0.00% | 0.00% | 0.55361 / 0.35158（4,992） | 1,113.17 / 128.14 |
| C 双 σ | 99.96% | 30.02% | 4.84% | 4.10% | 0.24237 / 0.16117（4,998） | 117.52 / 13.10 |

- [x] **分支与失败分析。** [分支分组](task3-4/results/branches_abc.csv)允许同题跨组。[实际步数统计](task3-4/results/steps_abc.csv)显示两步及三步题合计仅净增 1 题。报告第 13 页以第 147、117 题说明反射点误差和分支不一致，第 14 页分析全离散输出与[舍入检验](task3-4/results/checks_abc.json)。
- [x] **归档与答辩。** [复算说明](task3-4/README.zh-CN.md) · [报告源码](task3-4/writing/latex/) · [答辩展示与讲稿](task3-4/defense/) · [AI 辅助记录](ai_usage.zh-CN.md)

[任务二早停主实验](simplex/runs/README.zh-CN.md)、[规模拟合](simplex/scaling/README.zh-CN.md)及 [QM9 泛化实验](qm9/README.zh-CN.md)分别报告。
