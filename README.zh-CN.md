![UniSigma · 离散与连续对象的统一建模](docs/figures/unisigma.svg)

<div align="center">

[English](README.md) · **简体中文**　 | 　[研究索引](docs/README.zh-CN.md) · [理论推导](docs/theory.zh-CN.md) · [模型代码](experiments/simplex/simplex/joint_mixed.py) · [模型权重](experiments/simplex/runs/README.zh-CN.md) · [复现指南](REPRODUCE.zh-CN.md)

</div>

**UniSigma** 是一个统一建模离散符号、连续标量与向量的自回归 Transformer。三类对象共享同一嵌入空间，**每个对象只占一个序列位置**。模型在每一步自主选择下一个对象的类型，并在选中连续对象时预测其数值。

## 模型架构

![统一嵌入进入每一层 Transformer，解码器用同一查询向量为符号、标量和二维点打分。](docs/figures/architecture.zh-CN.png)

*在 333K 模型中，`REFLECT` → `(0.5, 0.5)` → `0.28125` 依次占三个位置。图中展示共享尺度解码器，UniSigma 将其中的尺度拆成两个独立学习的输出。*

1. **统一仿射嵌入。** 在单纯形模型中，离散符号对应可学习的点，标量映射到直线，二维坐标映射到平面。[解码器](experiments/simplex/simplex/joint_mixed.py)复用输入端的基，将同一查询向量投影到各连续子空间，以投影坐标作为条件均值。
2. **注意力直接读取原始嵌入。** 每个[注意力头](experiments/simplex/simplex/model.py#L61-L83)将本层的值向量 V 与原始嵌入的一个分片拼接。这样，每个头都能用同一组注意力权重读取上下文特征和原始嵌入分片。
3. **双 σ 联合解码。** 解码器在各候选空间上对高斯核积分，将所得质量统一归一化。槽位尺度 $\sigma_s$ 控制各对象的选择概率，数值尺度 $\sigma_v$ 描述选中连续对象后的预测不确定性。

$$
p(j,y\mid h)=\pi_j(h;\sigma_s)\,\mathcal{N}\!\left(y;\mu_j(h),\sigma_v^2 I_{d_j}\right)
$$

对离散符号，联合分布只保留槽位概率 $\pi_j$。令 $\sigma_s=\sigma_v$ 即可恢复共享尺度模型。分开学习后，槽位选择和数值拟合可以各自采用适合的尺度。[数学推导](docs/theory.zh-CN.md) · [反例](experiments/simplex/ablations/src/counterexample.py) · [尺度干预](experiments/simplex/ablations/results/checks.json)

## 实验结果

- **[Nelder–Mead 单纯形搜索](experiments/simplex/README.zh-CN.md)**　3.16M 模型按验证损失选取第 38 轮权重。在 5,000 道题上，答案正确率为 **83.24%**，答案正确且整条轨迹通过回放检查的比例为 **62.18%**。
- **[尺度消融](experiments/simplex/ablations/README.zh-CN.md)**　固定约 1M 参数、训练三轮，拆分尺度后联合成功率从 **2.84% 提高到 4.10%**。净增的 63 题中，62 题只需一步更新。每组使用一个训练种子。
- **[QM9 分子建模](experiments/qm9/README.zh-CN.md)**　六组模型分别从头训练，以分子极化率为条件，联合预测 SMILES 符号和原子三维坐标。

## 快速开始

从仓库根目录运行以下命令，使用 Python 3.12 和随附的 3.16M 权重在 CPU 上生成一条完整的求解轨迹。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r experiments/simplex/requirements.txt
python experiments/simplex/demo.py
```

[训练与推理](experiments/simplex/README.zh-CN.md) · [规模实验](experiments/simplex/control-3epochs/README.zh-CN.md) · [基线对照](experiments/simplex/baselines/README.zh-CN.md) · [复现指南](REPRODUCE.zh-CN.md)
