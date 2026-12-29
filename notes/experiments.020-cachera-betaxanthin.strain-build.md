---
id: e37lo2055a07vhqkqd885bx
title: Strain Build
desc: ''
updated: 1798587371409
created: 1798587371409
---

## 2026.12.29 - The BY-Btx marker is a divergence between sources, not a call for us

The bench sheet carried a section headed "Settle this before ordering" which
concluded that BY-Btx is "most likely markerless ... with Table S1 copied from
CD-Btx." That was wrong twice over: it adjudicated a conflict that lives inside
the authors' own deposited materials, and it attached an invented mechanism (a
copy-paste from the donor's genotype) to the finding. Owner: "how is this ours
to decide? sounds like a divergence in source materials."

The three records, each read today rather than recalled:

- **The deposited pBTX2 map** (`pBTX002.gb`, sha256 `63f89c1e...`, 12,096 bp).
  The NotI fragment runs 1,529..10,798, 9,270 bp. It contains the two XII-5
  arms and the four genes, ending at `T\CYC1`; `AmpR` is the only gene left
  outside it, and there is no yeast selectable marker inside it at all.
- **Supplementary Methods S1**, verbatim: "pBTX2 was built from pBTX1 excluding
  the NTC marker with PCR with primers PR_DIV2288 and ANT_P494 and ligated into
  pCfB2909 with USER assembly." Both primers are annotated in the pBTX1 map, at
  471..496 and 7,978..7,999, which brackets tADH1 through the end of MjDOD and
  stops before the loxP-natMX-loxP module at 8,266..9,569.
- **Supplementary Table S1** gives BY-Btx the genotype
  `XII-5::TADH1-ARO7G141S-PTEF1-PPGK1-ARO4K229L-TTDH3-BvCYP76AD1-PTPI1-PCCW12-MjDOD-Pgossypii:NatMX:tTEF1gossypii`,
  and repeats the same string for all 22 knockout derivatives.

The main text adds a fourth statement, that the Btx-cassette is a "five-gene"
cassette including natMX, which is written about BY-Btx in the Results and about
pBTX1 in the Methods.

The sheet now records what each source says and names neither as correct. The
authors have not been asked. Both builds remain available: markerless from the
pBTX2 fragment, picked on yellow color, or selectable from the pBTX1 cassette
with an XII-5 gRNA, since pBTX1 carries no NotI site.

### The one thing that is ours

Which cassette to build is a decision, and it is the owner's, not the paper's.
For comparability against the CRI-SPA screen and against the 046 work, the
promoters and terminators are the part to copy exactly, since they set the
titer: ARO7 on pTEF1/tADH1, ARO4 on pPGK1/tTDH3, BvCYP76AD1 on pTPI1/tTDH3
(the same bidirectional terminator), MjDOD on pCCW12/tCYC1, with pTEF1-pPGK1
and pTPI1-pCCW12 as divergent pairs. Host is BY4741, not CEN.PK; the YKO
library every screen number came from is BY4741-derived.
