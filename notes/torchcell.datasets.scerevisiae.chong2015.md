---
id: 7d04lnsay85a2nf5o3p6v85
title: Chong2015
desc: ''
updated: 1796588765153
created: 1796588765153
---

## 2026.12.06 - Dev store build and L0-L4 verification

Built under slurm (jobs 8581-8584, `--retire-existing --verify`). Source: `torchcell/datasets/scerevisiae/chong2015.py`. Every gate-class rule passed on all four stores; the L4 genome rule is a finding, not a gate.

| Store | Stored records | L0 structural | L1 count (observed / expected) | L2 value fidelity | L3 genotype, environment, quotes | L4 gene_containment_sgd (report) |
|---|---|---|---|---|---|---|
| ProteinAbundanceChong2015Dataset | 70086 | pass | 70086 / 70086 | pass | pass | 4105 of 4117 released ORFs in S288C; 12 outside |
| ProteinMoleculesChong2015Dataset | 52608 | pass | 52608 / 52608 | pass | pass | 4090 of 4102; 12 outside |
| ProteinFoldChangeChong2015Dataset | 56061 | pass | 56061 / 56061 | pass | pass | 3909 of 3920; 11 outside |
| LocalizationChong2015Dataset | 50983 | pass | 50983 / 50983 | pass | pass | 4078 of 4090; 12 outside |

Outside ORFs (released names stored as released, nothing dropped): YAR044W, YBR100W, YDR474C, YFL006W, YFR024C, YGL046W, YGR272C, YJL012C-A, YJL018W, YJL021C, YPR090W (plus YJL017W in three stores).

Processed LMDB sizes on disk: 0.551 GB, 0.414 GB, 0.441 GB, 0.401 GB (abundance, molecules, fold change, localization).

## 2026.12.06 - Independent review: counts, quotes, and what is not stored

Recounted from the pinned raw files (`si2.xls`, `si3.xlsx`, `si4.xls` in `$DATA_ROOT/torchcell-raw/chongYeastProteomeDynamics2015/si/`), independent of the loader:

| Store | Released (counted) | Stored | Difference |
|---|---|---|---|
| ProteinAbundanceChong2015Dataset | 70086 non-blank Table S1A cells (4144 ORFs x 18 screens = 74592; 4506 "NA") | 70086 | 0 |
| ProteinMoleculesChong2015Dataset | 52608 non-blank Table S1D cells (21984 "NA": the 4506 above plus 17478 cells at or below the Log2(Ig) -11 background, which the release leaves untransformed) | 52608 | 0 |
| ProteinFoldChangeChong2015Dataset | 56061 non-blank Table S4 cells (4108 ORFs x 15 screens = 61620; 5559 blank) | 56061 | 0 |
| LocalizationChong2015Dataset | 50983 rows over the 18 Table S2 sheets (no blank score cell, no repeated ORF in a sheet) | 50983 | 0 |

Table S1A, S1B and S1C have the same blank mask cell for cell, and Table S1D is blank wherever S1A is. 27 ORFs are "NA" in all 18 screens of Table S1A, so the abundance store names 4117 distinct ORFs, not 4144. The minimum Table S1C cell count is 16 and no Table S1B SD is 0. Table S2 row sums run from 0.0309 to 2.21, as the leaf's docstring states. Thirteen of thirteen sourced quotes are verbatim substrings of `paper.md` and `si/si1.md`, whose sha256 match the pins.

What the release carries that no store holds, and why:

- **Table S1E** (8 strain rows): the query strains behind each screen. Not records; the screen-to-strain map is kept on `SCREENS`, and the shared SGA background is stated in the module docstring rather than on every genotype.
- **Cell shading in Table S1A** (grey, Log2(Ig) < -11) **and Table S4** (green or red, the dPL abundance-change calls): analysis flags carried as cell formatting, derivable from the stored values and the stated cutoffs; not stored.
- **Table S5** (`si5.xlsx`, 676 proteins): the Table S4 dPL values of the proteins called as changed, beside ESR transcript calls taken from Gasch et al.; a subset of stored values plus another paper's calls.
- **Table S6A-B** (`si6.xlsx`): comparisons of the computed localization changes with manual calls and with Tkach 2012; analysis, not measurements.
- **Tables S3 and S7** (`si7.docx`) and the classifier files (`si8.zip`, a tar archive of `ALMs/*.cys`): the 52 ambiguous-localization calls, the LOC-score cutoffs and the trained localization models; analysis and software, not per-strain measurements.

Flags for the owner, none blocking:

- The NAT dose in the medium is printed `100  g/ml` in the MinerU OCR of `si/si1.md` (and in `si1_content_list.json` and `si1_middle.json`): the unit prefix is lost, so the NAT `MediaComponent` carries no concentration, with the loss written in its `note`. Re-OCR of `si1.pdf` would let it be sourced.
- Table S1 stores YKL134C's `Gene name` cell as an Excel date (2010-10-01, the usual mangling of a name like `OCT1`); the loader stores the ORF as the perturbed gene name there and in each Table S2 and S4 row that carries the same date, rather than guess the name.
- `protein_abundance_se` is Table S1B's SD over cells divided by `sqrt(n_cells)` (the field is an SE); with `n_replicates = n_cells` stored beside it, the released SD is recovered exactly as `SE * sqrt(n)`.
