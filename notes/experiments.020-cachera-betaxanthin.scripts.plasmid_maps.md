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
