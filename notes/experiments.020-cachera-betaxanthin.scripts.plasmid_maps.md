---
id: pa0y7t6agv6hggz6j4fem77
title: Plasmid_maps
desc: ''
updated: 1798584472972
created: 1798584472972
---

## 2026.12.29 - Plasmid maps for the betaxanthin bench sheet

`experiments/020-cachera-betaxanthin/scripts/plasmid_maps.py` draws the two
betaxanthin plasmids and the fragment that is actually transformed, as one
179 mm figure for
[[betaxanthin-strain-build|notes-tex/wet-lab/betaxanthin-strain-build]].

![](./assets/images/020-cachera-betaxanthin/plasmid_maps.svg)

### What is measured rather than quoted

Everything on the panels is read off the deposited GenBank maps in the mirror,
`$DATA_ROOT/torchcell-library/cacheraCRISPAHighthroughputMethod2023/si/plasmids/`,
and the script prints each file's sha256 as it runs:

| file | length | sha256 |
|---|---|---|
| `pBTX001(ante113).gb` | 15,098 bp | `bbaca60509e07922...` |
| `pBTX002.gb` | 12,096 bp | `63f89c1eaa13f888...` |

The restriction sites are computed from the sequence, not taken from the text:

```text
NotI in pBTX1: none
NotI in pBTX2: [1527, 10797]
NotI fragment of pBTX2: 1528..10797, 9270 bp
```

That is the independent check on the bench sheet's two route claims. pBTX2
releases a 9,270 bp fragment carrying both arms and the four genes, and pBTX1
cannot be cut with NotI at all, so its cassette has to go in by the guide route.

### Three decisions worth recording

- **pycirclize for the circular panels, dna_features_viewer for the linear one.**
  dna_features_viewer stacks every label in rows above the circle; at fifteen
  features that left the map a sixth of the panel and the labels five times
  their type size. pycirclize puts each label on a radial leader at the
  feature's own angle.
- **`pUC\ori` is not drawn.** The deposited pBTX2 map annotates it as
  `rep_origin 1..12096`, the whole plasmid, which to scale is a ring covering
  every other feature. pBTX1's own pBR322 origin is annotated over 620 bp, which
  is what a bacterial origin spans. The caption says the feature was left out.
- **Two labels are the paper's, not the map's.** The maps name the heterologous
  genes by activity, `CYP76AD/P450 fusion` and `DOPA 4,5 dioxygenase`; the
  panels print `BvCYP76AD1` and `MjDOD` so the figure and the prose agree. The
  substitution is a two-entry table in the script and is stated in the caption.

### Two things that silently break the true-size contract

- **pycirclize sets `savefig.bbox` to `tight` on import.** With labels reaching
  outside the axes the tight box is larger than the canvas, so a figure authored
  at 179 x 112 mm was written at 205 x 136 mm and no longer fit the text block.
  The saves run inside `plt.rc_context({"savefig.bbox": "standard"})`.
- **`PLOT_SLUG` must be set before the `include` in the document Makefile.**
  `PLOT_SRCS` is computed with `:=` at include time, so a value assigned after
  it is read too late and `make plots` looks in a directory named for the
  document rather than for the experiment.

## 2026.12.29 - The clearance rule now applies to matplotlib panels

Owner, on panel c: "in c the text interferes with top box, this is a common issue
please fix in related skill." The rule it breaks is the one written down for
draw.io figures, no glyph within 0.4 mm of a line, and there was nothing to
enforce it on a matplotlib panel: the thesis repo's `drawio_text_clearance.py`
reads a `.drawio` XML, which a matplotlib figure does not have.

`torchcell.utils.text_clearance_findings(fig)` is the matplotlib half.
It grows each label's ink box, measures it against the outline of every stroked
patch in the figure, and reports the gap in millimeters;
`assert_text_clearance(fig)` is the raising form. Tested in
`tests/torchcell/utils/test_text_clearance.py` against figures whose geometry is
known exactly, including the assertion that the reported number IS the measured
gap.

This figure went from **52 findings to 0**. What they were:

- **The label boxes in panel c**, the ones the owner saw. `boxstyle="round"`
  rounds the corners into the padding, and a mathtext superscript sits in the
  corner the curve eats, so `ARO7$^{G141S}$` touched its own frame at the
  default pad. Fixed by widening every label box to `pad=0.55`.
- **Every label in panels a and b**, set against the track ring by pycirclize's
  defaults. Fixed with `annotate(min_r=86, max_r=95)` and
  `xticks_by_interval(label_margin=8.0)`.
- **The panel letter c**, which sat on the axes box. Fixed by using
  `panel_label`, which raises it clear.

### Three bugs the check had first, each worth knowing

- `Patch.get_transform()` already composes the patch transform, so adding
  `get_patch_transform()` applies the shape twice.
- `Path.transformed` moves vertices only. Under a polar transform an arc's
  control points then imply a straight chord across the panel, and every label
  of a circular map reports a crossing it does not have. `transform_path`
  interpolates.
- `CLOSEPOLY` carries a placeholder vertex, usually `(0, 0)`. Read literally it
  draws a segment to the bottom-left corner of the figure, which crosses nearly
  every label on the page.
- `get_edgecolor()` can return the STRING `"none"`, whose length is 4 and whose
  fourth character is `"e"`, so `edge[3] == 0.0` reads an edgeless white backing
  patch as a drawn line.
