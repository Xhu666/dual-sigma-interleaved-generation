[English](theory.md) · **简体中文**　|　[UniSigma](../README.zh-CN.md)

# 从仿射子空间积分到双 σ 解码

[单纯形研究报告](../paper/simplex.pdf) · [研究索引](README.zh-CN.md) · [十二候选反例与实测](../experiments/simplex/ablations/README.zh-CN.md) · [七篇文献的 BibTeX](references.bib) · [模型实现](../experiments/simplex/simplex/joint_mixed.py)

**研究问题**　模型选择下一个对象和预测该对象的数值时，共用一个尺度会带来什么约束？

例如，求解器先输出 `REFLECT`，再给出反射点及其函数值，随后根据大小关系选择扩张或其他操作。模型既要判断当前该输出指令、标量还是二维点，也要在选中数值对象时给出准确的值。若两项损失对同一尺度提出相反要求，共享尺度头收到的梯度可能恰好为零。

**理论结论**　把一个条件尺度拆成两个，能保留共享模型的全部条件分布，并解除两项损失在同一个尺度输出上的直接约束。第 4 节给出可手算的反例。拆分后仍共享主干和查询，最终准确率要用 A、C 两组的同条件实验判断。

## 1. 七篇文献分别支持什么

写概率模型时先读 Loza 和 Farinhas，写几何打分时读 Simon，讨论双 σ 时对照 Kendall 和 Seitzer。表中的公式号按链接版本标注。第 2 至 5 节将这些思想用于本项目，推导针对仓库中的具体实现。

| 原文与阅读位置 | 可引用的结论 | 本项目的对应设计与差异 |
|---|---|---|
| Loza 等，[multivariateGPT](https://arxiv.org/html/2505.21680v2)，2025 预印本，§2.2–2.3，式 (5)–(8) | 每一步建模类别与取值，联合似然分成类别概率和给定类别的数值密度。 | 与我们的概率分解最接近。该文使用分类头和条件分布头。我们的类别分数与条件均值来自同一查询和同一组仿射子空间。 |
| Golkar 等，[xVal](https://arxiv.org/pdf/2310.02989)，2023 预印本，§2.1–2.2、图 1 | 数值可以沿可学习方向连续编码，并用数值预测头读出。 | 标量直线具有相似动机。本项目还为二维点学习平面，读出时复用输入的基。 |
| Farinhas 等，[Sparse Communication via Mixed Distributions](https://arxiv.org/pdf/2108.02658)，ICLR 2022，§3.2，定义 1、2 | 在多面体上用直和测度处理不同维度的面，可先选面再给出面内条件密度。 | 我们借用直和测度的思路，把各类对象写成带标签的不交并。文中的概率单纯形与本项目的 Nelder–Mead 搜索三角形是不同的数学对象。 |
| Simon 等，[Adaptive Subspaces for Few-Shot Learning](https://openaccess.thecvf.com/content_CVPR_2020/papers/Simon_Adaptive_Subspaces_for_Few-Shot_Learning_CVPR_2020_paper.pdf)，CVPR 2020，式 (2)–(3) | 可以用查询到类仿射子空间的投影残差打分，再用 softmax 分类。 | 这里各候选的维度不同。对高斯核积分会引入维度项，且投影坐标还用于生成数值。 |
| Zhou 等，[Value Residual Learning](https://aclanthology.org/2025.acl-long.1375.pdf)，ACL 2025，式 (5) | ResFormer 将第一层投影后的 V 与当前层 V 加权相加，让后层访问早期信息。 | 我们按头拼接原始输入嵌入的切片和当前层 V。两种方法的来源与合并方式均有差异。 |
| Kendall 等，[Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics](https://arxiv.org/pdf/1705.07115)，CVPR 2018，式 (8)–(10) | 该文为分类与回归引入任务级尺度，分析其对似然和训练权重的影响。 | 我们的两个尺度随前缀变化。槽位尺度还决定维度项，作用超过普通 softmax 温度。 |
| Seitzer 等，[On the Pitfalls of Heteroscedastic Uncertainty Estimation with Probabilistic Neural Networks](https://arxiv.org/pdf/2203.09168)，ICLR 2022，§3.2 | 高斯负对数似然按预测方差的倒数缩放均值梯度，可能导致部分样本学习不足。 | 该机制在共享和双 σ 中都存在。要判断本任务哪些步骤受影响，需要按数值角色分别看误差。 |

这些工作支持概率分解、表示方式和优化动机。引用时把投影积分公式、两种尺度的比较和下文反例归为本项目的推导。本文没有对整套架构作首创性判定。

## 2. 一次生成如何同时覆盖符号和数值

给定已生成的前缀，记 Transformer 最后一个隐藏向量为 $h$，解码查询为 $q=W_qh+b_q$。下文省略时间下标。这里的 $q$ 是输出层查询，与各注意力头内部的 Q 有不同用途。

| 候选对象 $j$ | 维数 $d_j$ | 在嵌入空间中的表示 |
|---|---:|---|
| 每条指令、`RETURN`、`<EOS>` | 0 | 每个符号各对应一个可学习的点 |
| `SCALAR`，如函数值 | 1 | 一条仿射直线 |
| `POINT`，如反射点 | 2 | 一个仿射平面 |

**概率空间** 令 $J$ 为有限候选集。用标签区分不同对象，令 $\mathbb R^0$ 只含一个元素，$\lambda_0$ 赋予它单位质量，$\lambda_d$ 在正维空间中表示 Lebesgue 测度。一步输出及其参考测度为

$$
\mathcal X=\bigsqcup_{j\in J}\bigl(\{j\}\times\mathbb R^{d_j}\bigr),
\qquad
\nu=\sum_{j\in J}\delta_j\otimes\lambda_{d_j}.
$$

沿用 [Farinhas 等的直和测度思路](https://arxiv.org/pdf/2108.02658)和 [Loza 等的类别与数值分解](https://arxiv.org/html/2505.21680v2)，单步联合密度写作 $p(j,y\mid h)=\pi_j(h)f_j(y\mid h)$。离散符号取 $f_j=1$。连续候选先把密度积分为总质量，再与符号比较，因此不会直接比较某点的概率密度与某个符号的概率。即使两类嵌入在几何上相交，输出标签仍有区分。仅凭交点处的嵌入向量，未必能恢复标签。

**坐标与尺度** 数值在训练集共同均方根 $S\approx5.0303$ 下归一化，以下 $y$ 都用归一化单位。选择参考测度及数值单位是建模约定。跨维度比较依赖这些约定，改变单位后需同步处理尺度和密度。原始单位用于[最终评分](../experiments/simplex/simplex/scoring.py)。

**同一套基用于输入和读出** 写 $E_j(y)=b_j+U_j y$，假设数值基满列秩、正交化后 $U_j^\top U_j=I_{d_j}$。于是已知类别时，$U_j^\top(E_j(y)-b_j)=y$。这给出嵌入层的精确左逆。它只约束同一数值基内部的列，允许离散嵌入与数值基有非零内积，也允许直线与平面方向重叠。此性质不保证经过注意力和前馈层后仍能精确恢复输入。

## 3. 从几何距离推导槽位概率和训练损失

### 3.1 查询到每个候选的投影

参照 [Simon 等的子空间距离](https://openaccess.thecvf.com/content_CVPR_2020/papers/Simon_Adaptive_Subspaces_for_Few-Shot_Learning_CVPR_2020_paper.pdf)，给定 $q$，定义投影坐标、投影点和残差距离

$$
\mu_j=U_j^\top(q-b_j),\qquad
z_j=b_j+U_j\mu_j,\qquad
D_j^2=\lVert q-z_j\rVert^2.
$$

对于符号，取 $z_j=b_j$，没有连续坐标。由 $U_j^\top(q-z_j)=0$ 及列正交性，平方距离分解为

$$
\lVert q-E_j(y)\rVert^2
=D_j^2+\lVert y-\mu_j\rVert^2.
$$

第一项度量查询离候选子空间多远，第二项度量候选空间内部的数值误差。两项相加的等式是后面闭式积分的关键。

### 3.2 先积分，再对候选归一化

取正的槽位尺度 $\sigma_s(h)$。在上述参考测度下，每类使用相同幅度的未归一化高斯核。沿候选的全部数值坐标积分，得到

$$
\begin{aligned}
M_j
&=\int_{\mathbb R^{d_j}}
  \exp\left(-\frac{\lVert q-E_j(y)\rVert^2}{2\sigma_s^2}\right)
  \,\mathrm d\lambda_{d_j}(y)\\
&=\exp\left(-\frac{D_j^2}{2\sigma_s^2}\right)
  (\sqrt{2\pi}\,\sigma_s)^{d_j},\\
a_j&=\log M_j=d_j\log(\sqrt{2\pi}\,\sigma_s)-\frac{D_j^2}{2\sigma_s^2},
\qquad
\pi_j=\frac{\exp(a_j)}{\sum_{i\in J}\exp(a_i)}.
\end{aligned}
$$

若所有候选同维，维度项在 softmax 中抵消。若一个标量和一个符号与查询等距，两者的质量比为 $\sqrt{2\pi}\,\sigma_s$。因此改变 $\sigma_s$ 可能改变两者的排序，即使查询没有移动。

代码把 $-D_j^2/2$ 展开，去掉对所有候选相同的 $-\lVert q\rVert^2/2$，保留 $q^\top b_j-\lVert b_j\rVert^2/2+\lVert\mu_j\rVert^2/2$。再除以 $\sigma_s^2$ 并加维度项，所得 logits 与上式有相同的 softmax。符号的投影坐标项取零。

### 3.3 给定对象后的数值分布

**A 组共享 σ** 将同一核在已选类别内归一化，得到均值 $\mu_j$、协方差 $\sigma_s^2 I_{d_j}$ 的高斯分布。

**C 组双 σ** 保留 $\pi_j$ 和 $\mu_j$，另用一个正的条件尺度 $\sigma_v(h)$ 生成标量或二维点。两个坐标共用该尺度。因为每个条件密度积分为 1，所以

$$
\sum_{j\in J}\int \pi_j f_j(y\mid h)\,\mathrm d\lambda_{d_j}(y)
=\sum_{j\in J}\pi_j=1.
$$

双 σ 通过“槽位质量乘条件密度”定义联合分布。两个尺度不等时，不能再把两部分都归因于同一个各向同性高斯核。

真实类别记为 $k$，残差为 $e=\mu_k-y$。单位置负对数似然为

$$
\ell=\underbrace{-\log\pi_k}_{\ell_s}
+\underbrace{d_k\log(\sqrt{2\pi}\,\sigma_v)
+\frac{\lVert e\rVert^2}{2\sigma_v^2}}_{\ell_v}.
$$

离散目标的 $\ell_v=0$。记题目的前 8 个对象为 $x_{1:8}$，第 $t$ 个对象为 $x_t=(j_t,y_t)$，$h_t$ 只由 $x_{<t}$ 决定。对一条正常结束于第 $T$ 个对象的轨迹，条件联合密度为

$$
p(x_{9:T}\mid x_{1:8})=\prod_{t=9}^{T}\pi_{j_t}(h_t)\,f_{j_t}(y_t\mid h_t).
$$

训练时输入真实前缀，对整批有效目标的单位置损失求平均，计入 `<EOS>`，忽略填充。连续密度可以超过 1，联合负对数似然也可以为负。

## 4. 双 σ 究竟解除了什么约束

### 4.1 共享模型是双 σ 的特例

记 $s=\log\sigma_s$、$v=\log\sigma_v$。A 组用同一个线性读出给出两个尺度，因此 $s=v$。C 组从同一个 $h$ 读出两个标量

$$
s=w_s^\top h+c_s,\qquad v=w_v^\top h+c_v.
$$

固定主干、查询和各子空间，把 A 组的尺度权重与偏置复制给 C 组的两个读出，所有前缀下的 $\pi_j$ 和 $f_j$ 就逐项相同。因此，在相同主干宽度下，C 组能表示 A 组的每个条件分布。实现中两个尺度初值均为 0.1，复制参数后独立更新。隐藏宽度为 $H$ 时新增 $H+1$ 个参数，333K 配置增加 97 个。

这条包含关系约束的是可表示的分布集合。有限轮训练能否找到更好的解、解是否泛化到新题，还受优化过程和数据影响。

### 4.2 两个损失如何影响尺度

先把条件均值和对数尺度看成两个输出量，分别对数值损失求偏导，得到

$$
\frac{\partial\ell_v}{\partial\mu_k}=\frac{e}{\sigma_v^2},
\qquad
g_v=\frac{\partial\ell_v}{\partial v}
=d_k-\frac{\lVert e\rVert^2}{\sigma_v^2}.
$$

相同残差下，数值尺度扩大一倍，均值梯度缩小到四分之一。这是 [Seitzer 等](https://arxiv.org/pdf/2203.09168)分析的逆方差加权机制。它在 A、C 两组都存在。

另一方面，固定 $q$、$b_j$ 和 $U_j$，由 $\partial a_j/\partial s=d_j+D_j^2/\sigma_s^2$ 和 softmax 交叉熵可得

$$
g_s=\frac{\partial\ell_s}{\partial s}
=\sum_j\pi_j\left(d_j+\frac{D_j^2}{\sigma_s^2}\right)
-\left(d_k+\frac{D_k^2}{\sigma_s^2}\right).
$$

A 组对共享对数尺度的导数为 $g_s+g_v$。C 组的两个尺度输出分别接收 $g_s$ 和 $g_v$。当二者异号时，合并可能削弱甚至完全抵消这一步的尺度梯度。

### 4.3 一个可以手算的抵消例子

取二维嵌入空间，只有一个标量候选 $E(y)=(y,0)$ 和一个离散符号 $b=(0,2)$。令 $q=(0,0)$，两个尺度均为 1，真实类别为标量。查询离直线的距离为 0，离符号的距离为 2。按第 3 节的积分，符号概率为

$$
p=\frac{e^{-2}}{\sqrt{2\pi}+e^{-2}}.
$$

标量的投影均值为 0。取真实数值 $y=\sqrt{1+3p}$，代入两个导数即可得到

$$
g_s=(1-p)\cdot 1+p\cdot 4-1=3p,\qquad
g_v=1-y^2=-3p.
$$

共享尺度的一阶导数为零，但两个损失各自的尺度导数都非零。分开后，沿 $(\Delta s,\Delta v)=(-\varepsilon,+\varepsilon)$ 移动时，损失的一阶变化为 $-6p\varepsilon$，对足够小的正步长可使损失下降。这个例子说明，共享尺度处于驻点时，两个独立尺度仍可能有下降方向。

**适用范围** 例子固定了查询和嵌入，只讨论一个位置的两个尺度输出。真实训练用批量平均、AdamW 和梯度裁剪。即使共享尺度导数为零，查询及主干仍可能更新。该例不能预测实际测试准确率的升降。

### 4.4 哪些路径仍然共享

固定两个尺度，联合损失对查询的直接梯度为

$$
\nabla_q\ell=
\frac{\sum_j\pi_j z_j-z_k}{\sigma_s^2}
+\frac{z_k-E_k(y)}{\sigma_v^2}.
$$

第一项来自对象选择，第二项来自连续误差。它们仍会同时更新查询、共享隐藏状态和几何表示。实现中 `detach().clone()` 用于初始化第二个尺度的截距，后续训练没有切断两个损失回到主干的梯度。

**推理时的可检验结论**　保持权重和其他输出固定，只在生成时替换 $\sigma_v$。贪心解码选择概率最大的候选，遇到数值对象就写回 $\mu_j$，两个操作都不读取 $\sigma_v$。在相同并列处理规则和有限数值下，用前缀归纳可知整条贪心轨迹不变。随机解码遇到数值对象时写回 $\mu_j+\sigma_v\xi$，其中 $\xi$ 是标准正态噪声，改变尺度会改变条件采样分布。重新训练双 σ 后，查询和主干也会变化，因此两组贪心结果仍可能不同。

## 5. 为什么每层注意力都能读取原始输入

对一个注意力头，令 $A$ 为该头按 Q、K 算出的因果注意力矩阵，$V$ 为当前层投影后的值，$E^{(r)}$ 为原始输入嵌入分给第 $r$ 个头的切片。按特征维拼接记为 $\operatorname{concat}$。由矩阵乘法的分配律，

$$
A\,\operatorname{concat}(V,E^{(r)})
=\operatorname{concat}(AV,AE^{(r)}).
$$

同一组注意力权重同时读取上下文特征与原始嵌入。这里的原始嵌入已经过数值归一化和仿射编码，且没有经过当前层的 LayerNorm。训练时还会学习后续输出投影如何组合两路信息。若注意力选错历史位置，两路都会读错，因此保留输入通道本身无法保证精确复制数值。A、C 应同时保留这条通道，以隔离尺度拆分的效果。

## 6. 公式与仓库代码对照

| 数学对象 | 对应实现 | 阅读要点 |
|---|---|---|
| 数值单位 $S$、目标序列 | [data.py](../experiments/simplex/simplex/data.py#L55-L85) · [solver.py](../experiments/simplex/simplex/solver.py#L1-L35) | 训练集计算共同 RMS，二维点算一个对象。 |
| $b_j,U_j$ 和 $E_j$ | [joint_scalar.py](../experiments/simplex/simplex/joint_scalar.py#L53-L67) · [joint_mixed.py](../experiments/simplex/simplex/joint_mixed.py#L19-L39) | 标量方向归一化，二维基逐列正交化。 |
| 原始输入拼接到 V | [joint_scalar.py](../experiments/simplex/simplex/joint_scalar.py#L69-L83) · [model.py](../experiments/simplex/simplex/model.py#L61-L83) | 追踪 `value_embedding`、`payload` 和 `torch.cat`。 |
| 投影坐标与 $a_j$ | [符号和直线](../experiments/simplex/simplex/joint_scalar.py#L93-L117) · [二维平面](../experiments/simplex/simplex/joint_mixed.py#L44-L53) | `masses` 存放未归一化的对数分数，`log_width` 对应积分的维度项。 |
| $\ell_s+\ell_v$ | [joint_mixed.py](../experiments/simplex/simplex/joint_mixed.py#L55-L69) · [train.py](../experiments/simplex/train.py#L44-L51) | `logsumexp - selected` 给出槽位损失，`conditional` 只在数值位置生效。 |
| $s,v$ 的读出 | [SplitSigmaDecoder](../experiments/simplex/simplex/joint_mixed.py#L72-L96) | `slot` 用于所有候选打分，`value` 决定返回给条件高斯的对数宽度和精度。 |
| 真实前缀与自主生成 | [evaluate.py](../experiments/simplex/simplex/evaluate.py#L31-L114) · [scoring.py](../experiments/simplex/simplex/scoring.py#L43-L101) | 用真实前缀诊断单步误差，用自主生成检验整条链。 |

## 7. 从理论推导到控制变量实验

**比较对象**　A 组共享 σ 与 C 组双 σ 用于隔离尺度拆分的影响。B 组全离散链用于检验连续表示。三组的配置与结果见[同题评测](../experiments/simplex/ablations/README.zh-CN.md)。

**实验前预测**　以下是可选的验证方案。已有的三轮验证结果应标作探索性观察。只对尚未查看结果的新增比较提前记录假设、规模、随机种子、预算和判断标准。

| 层次 | 可检验的预测 | 证据与判断标准 |
|---|---|---|
| 实现一致性 | 把同一共享尺度头的参数复制给双头，并复用其余权重时，两者的分布相同。 | 对同一前缀比较候选概率、条件均值、尺度与逐位置 NLL。超过预先规定的浮点容差时，先查权重或实现差异。 |
| 生成机制 | 固定同一组权重，只改变数值尺度，贪心结果不变。 | 比较完整输出对象与结束位置。出现差异时检查是否改动了槽位尺度、均值、缓存或解码方式。 |
| 训练效果 | 一个可选的经验假设是，在相同训练预算下，C 的类型命中率高于 A。其余指标作为诊断项。 | 预先指定主指标为真实前缀下的类型命中率。若 C 未高于 A，该方向性预测未获支持。另报反射点平均欧氏误差与自主生成联合成功率，分别解释。 |

**实际比较时的注意事项**

- 现有 [333K 固定三轮配置](../experiments/simplex/control-3epochs/333k/config.json)可作为预算示例。A、C 保持主干、数据顺序、有效批量、优化器、学习率日程、选模方式和解码规则一致。报告新增的尺度参数。早停与固定三轮的结果分列。
- [固定轮次训练](../experiments/simplex/train_fixed.py)使用 `--shared` 选择 A 组，默认选择 C 组。[评估入口](../experiments/simplex/simplex/evaluate.py#L162)根据权重中是否含独立的数值尺度参数选择相应解码器。可直接复用[三轮权重与验证记录](../experiments/simplex/baselines/README.zh-CN.md)。[早停训练](../experiments/simplex/train.py#L157)用于双 σ 主实验。
- 类型命中率取 `teacher_forced.type_correct / teacher_forced.targets`，它把所有离散指令视作同一大类。具体指令命中率取 `teacher_forced.symbol.correct / teacher_forced.symbol.targets`。用 `reflect_point_distance` 查看真实反射点位置的平均误差，避免只挑选模型判断类型正确的位置。
- 主测试使用同一份 [5,000 道测试题](../experiments/simplex/data/splits.json)，汇报 `free.joint / free.samples`，保留失败题。该批题此前用于选模后的权重比较，沿用这批题时写明这一点。不同规模的 scaling 与 QM9 泛化实验可作补充。
- 把预测、实际配置、逐题输出和反例一同交给报告撰写人。若类型更准但联合成功率下降，检查具体指令、数值误差和首个回放错误，避免仅凭总分判定原因。

**后续验证**　上表保留最初的可选方案。实际[复测约定](../experiments/simplex/ablations/protocol.zh-CN.md)选用 1M 的第三轮权重，以自由生成联合成功率为主指标。见[十二候选反例](../experiments/simplex/ablations/results/counterexample.json)、[参数复制与干预记录](../experiments/simplex/ablations/results/checks.json)及[配对分析](../experiments/simplex/ablations/results/paired.json)。文献条目见 [BibTeX](references.bib)，新增工作的分工见 [AI 辅助记录](../experiments/simplex/ablations/ai_usage.zh-CN.md)。
