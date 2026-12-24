**English** · [简体中文](README.zh-CN.md)　|　[UniSigma](../../../README.md)

# Integrating Task 3 into the group report

This package contains four main pages and two appendix pages. Text, equations, tables and references are editable. Page three uses a vector PDF for the contour plot. Select XeLaTeX in Overleaf.

## Preview

Compile `example.tex` as a standalone project with `xelatex -interaction=nonstopmode -halt-on-error example.tex`. Run it twice to update references.

## Include in an existing Chinese manuscript

1. Place the integrate directory beside the main file. The document must support Chinese, for example via ctexart or ctexrep.
2. Add missing packages to the preamble. Skip colortbl if xcolor already loads it with the table option. Optional hyperref enables reference and source links.

```tex
\usepackage{amsmath,amssymb,graphicx,booktabs,array,tabularx,xcolor,colortbl}
```

3. Insert the following block at the desired position, preserving the trailing slash.

```tex
\begingroup
\def\TaskThreeNMPath{integrate/}
\input{integrate/taskthree-insert.tex}
\endgroup
```

If taskthree-insert.tex and taskthree-scales.pdf sit next to the main file, use `\input{taskthree-insert.tex}`.

## Layout

The fragment clears pages before and after insertion, inheriting headers, footers and continuous numbering. Pages start at 166 mm width and scale proportionally when constrained by width or height. Use a single column outside lists or floats. Narrow pages also shrink text. The fragment leaves the table of contents, section counters, figure numbers and bibliography numbering unchanged. Figure 1 and references [1]–[3] are local to Task 3. Macros and colors use a TaskThreeNM prefix and local scope. Margins, class and PDF metadata remain unchanged.

Earlier A4 builds at 166 and 140 mm each produced six pages. The narrower build included surrounding text to check page numbering, headers and existing short macros.
