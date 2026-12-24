**English** · [简体中文](README.zh-CN.md)　|　[UniSigma](../README.md) · [Research guide](../docs/)

# Manuscript and supporting materials

The [research report](report.pdf) covers the simplex benchmark and model (pp. 1–7), dual-scale theory and interventions (pp. 8–13), and paired evaluation (pp. 14–15). The original documents are in Chinese.

| Material | Source |
| --- | --- |
| Full manuscript | [XeLaTeX](manuscript/main.tex) · [Evaluation section](manuscript/evaluation.tex) |
| Simplex benchmark and model | [PDF](simplex.pdf) · [Editable document](simplex.docx) |
| Dual-scale analysis | [Standalone text](theory/dual-sigma.pdf) · [Source](theory/main.tex) · [Include in another manuscript](integrate/) |
| Presentation | [Slides](presentation/答辩展示.pdf) · [Talk script](presentation/talk.md) · [Q&A](presentation/qa.md) |

Compile `main.tex` twice with XeLaTeX from `manuscript/` or `theory/`. The full manuscript includes the first seven pages from `manuscript/simplex.pdf`. The [contour plot script](figure.py) uses NumPy, contourpy and reportlab.

The [original Overleaf archive](Overleaf.zip) and PDFs preserve the original publication layout. Use the unpacked sources above for current filenames and repository links.
