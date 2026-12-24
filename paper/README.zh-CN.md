[English](README.md) · **简体中文**　|　[UniSigma](../README.zh-CN.md) · [研究索引](../docs/README.zh-CN.md)

# 论文与配套材料

[研究报告](report.pdf)第 1–7 页介绍单纯形基准与模型，第 8–13 页推导双尺度解码并分析干预结果，第 14–15 页给出同题评测与结论。

| 内容 | 文件 |
| --- | --- |
| 完整稿件 | [XeLaTeX 主文件](manuscript/main.tex) · [评测章节](manuscript/evaluation.tex) |
| 单纯形基准与模型 | [PDF](simplex.pdf) · [可编辑文稿](simplex.docx) |
| 双尺度分析 | [独立文稿](theory/dual-sigma.pdf) · [源码](theory/main.tex) · [插入其他文稿](integrate/README.zh-CN.md) |
| 学术汇报 | [展示页](presentation/答辩展示.pdf) · [逐页讲稿](presentation/talk.zh-CN.md) · [问答](presentation/qa.zh-CN.md) |

在 `manuscript/` 或 `theory/` 目录用 XeLaTeX 编译两次 `main.tex`。完整稿件的前七页来自 `manuscript/simplex.pdf`。[等高线绘图脚本](figure.py)依赖 NumPy、contourpy 和 reportlab。

[原始 Overleaf 压缩包](Overleaf.zip)与 PDF 保留原版编排。当前文件名和仓库链接以展开后的源码为准。
