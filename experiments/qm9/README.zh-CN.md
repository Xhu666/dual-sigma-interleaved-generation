[English](README.md) · **简体中文**　|　[UniSigma](../../README.zh-CN.md)

# QM9 跨任务泛化性检验

本实验考察**双 σ 建模方法在另一类异构序列上的适用性**。单纯形任务统一建模指令、标量和二维点。在 QM9 上，模型以极化率 α 为条件，统一建模 SMILES 符号和三维坐标。适配模型在 QM9 上从随机初始化重新训练，未使用单纯形权重。该实验检验方法的跨任务泛化能力，不涉及零样本迁移。

## 同预算对照

各组均使用本地同一划分、同一批次顺序，训练种子 46，训练 3 轮、2,481 步，参数量约 333K。不同设计通过调整前馈层宽度匹配参数预算。UniGenX 对照是本地等规模自主交错版本，保留 20 步扩散坐标头，由模型决定槽位。未使用官方大模型权重，结果不等同于官方榜单。

| 方案 | 参数量 | 布局正确 | SMILES 合法 | 坐标间距合格 | 三项联合通过 |
|---|---:|---:|---:|---:|---:|
| [UniGenX 交错基线](runs/unigenx/) | 333,228 | 93.14% | 13.92% | 29.62% | 580 / 4.39% |
| [加 V 拼接](runs/value/) | 333,120 | 94.24% | 15.70% | 32.51% | 723 / 5.47% |
| [加联合打分与条件 σ](runs/integral/) | 333,103 | 99.57% | 20.52% | 30.14% | 913 / 6.91% |
| [两项都加](runs/both/) | 332,995 | 99.49% | 21.46% | 30.95% | 871 / 6.59% |
| [共享 σ 对照](runs/affine/) | 332,890 | 87.06% | 19.50% | 34.87% | 975 / 7.38% |
| [双 σ 主模型](runs/split/) | 332,963 | 98.03% | 20.35% | 37.31% | 1,043 / 7.89% |

![QM9 上的模型对照](comparison.png)

每个测试分子只给极化率，固定采样种子 2026，每个条件生成一次。13,219 个条件均计入分母。模型自主生成符号、XYZ 或 EOS，没有预先插入坐标或按语法重试。布局要求正常终止、至少一个原子、每个原子后恰有一个 XYZ，其他位置没有 XYZ。SMILES 由 RDKit 解析并清理。坐标检查要求正常终止、完整有限且原子间距均大于 0.4 Å。联合通过是最低有效性检查，不能据此判断化学稳定性或生成分子是否达到给定极化率。

双 σ 较本地 UniGenX 交错基线联合通过率高 3.50 个百分点，按测试分子配对的 95% 区间为 [2.92, 4.09]。相对联合打分改版高 0.98 个百分点 [0.35, 1.61]，但后者布局正确率更高。相对共享 σ，双 σ 的布局正确率提高 10.97 个百分点，联合通过率提高 0.51 个百分点 [−0.11, 1.14]。后一差异尚不确定。区间只反映样本差异，未覆盖跨训练种子的波动。

## 数据与来源

- [实际训练与评估数据](data/prepared.json) 包含三个数组 `train`、`valid`、`test`，分别有 52,880、13,219、13,219 行。每行依次为分子 ID、极化率、显式氢 SMILES 符号序列、按原子顺序排列的 XYZ 坐标。
- [划分清单](data/split-manifest.json) 记录每个子集的分子 ID。先匹配原子顺序，再用种子 42 打乱，按 80/10/10 切分。训练部分的一半留给性质分类器，未参与生成器训练。该本地划分未核实与官方完全一致。
- 数据来自 Ramakrishnan 等人的 [QM9 原始数据集](https://doi.org/10.6084/m9.figshare.978904_D12)（CC0）与[数据论文](https://doi.org/10.1038/sdata.2014.22)。这里提供本地预处理后的实际划分。
- 各模型目录含第三轮权重、配置、训练进度、自由生成逐条记录、几何诊断与耗时。[汇总和配对统计](comparison.json) 中的 `split_minus` 均以双 σ 减去相应对照。

如需从原始文件重建数据，在同一目录准备 `qm9.sdf` 与 `qm9.sdf.csv`，按下文安装依赖后，从 `experiments/qm9/` 运行 `python prepare.py /path/to/raw`。[预处理脚本](prepare.py)按归档清单核对分子顺序，输出到 `work/rebuilt/prepared.json`。训练默认读取原有数据。

## 如何复现

从仓库的 `experiments/qm9/` 目录执行以下命令。推荐 Python 3.12 独立虚拟环境，依赖版本见 [requirements.txt](requirements.txt)。原实验在 Apple Silicon 上使用 MPS。可将设备改成 cpu 或 cuda，硬件和软件差异可能改变抽样结果及耗时。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
python compare.py
```

`compare.py` 直接读取已发布的六组逐题记录及首次坐标诊断，按相同分子 ID 配对，结果写入 `work/comparison.json`。计算自由生成的比例差时，每次对各分子的配对差值重采样，共 50,000 次。几何误差单独在固定符号的 1,024 个分子上比较。

使用已发布权重重新生成时，可从以下两组开始。

```bash
python experiment.py generate split --device mps
python experiment.py generate unigenx --device mps
```

训练和评估新权重的示例为

```bash
python experiment.py train split --device mps --output work/retrained-split
python experiment.py generate split --device mps --checkpoint work/retrained-split/epoch-3.pt --output work/retrained-split
```

可把模型名换为 `split`、`affine`、`unigenx`、`value`、`integral`、`both` 中的任意一个。每个配置从对应的 `runs/模型名/config.json` 读取。训练使用新目录，评估时请指定尚未写入评估结果的目录。未指定 checkpoint 时始终加载发布的第三轮权重。

- `free.jsonl` 为主表对应的自主生成。按行求 `layout`、`valid`、`nonoverlap` 和 `joint` 的平均值即可复算各列比例。
- `teacher.jsonl` 给出真实前缀下的槽位判断，用于定位错误。条件尺度的分布保存在相应模型的 `sigma.json`。
- `geometry.jsonl` 在固定真实符号时单独度量坐标生成，统计口径与自由生成不同。

[模型实现](models.py) · [双 σ 坐标头](split_model.py) · [UniGenX 及组件对照](hybrid.py) · [采样与评分](sampling.py) · [评估流程](measure.py)
