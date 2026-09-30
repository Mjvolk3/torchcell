---
id: x0ojt2fq7cu9lbm3ebxbm0k
title: Crop_fig1_readme
desc: ''
updated: 1790271479433
created: 1790271479433
---

## 2026.09.24 - README shows the paper's own Figure 1, panels a to c

The README needed an overview image, and a hand-cropped screenshot would drift from the manuscript the moment Fig. 1 changes. This script derives the image from the paper's exported `paper/nature-biotech/figures/Fig1-torchcell-overview.pdf`, so the README always shows the same panels the manuscript does and the image has a regenerating script, per the artifact rule.

- Renders the PDF with poppler at 300 dpi, finds the blank horizontal band between the top panel row and the rest (searched in 35 to 65 percent of the page height), trims margins, and writes `Fig1-torchcell-overview-abc.png` to `ASSET_IMAGES_DIR`.
- Re-run from the repo root after Fig. 1 changes: `python paper/nature-biotech/scripts/crop_fig1_readme.py`.

![](./assets/images/Fig1-torchcell-overview-abc.png)
