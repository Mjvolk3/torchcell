---
id: jo4622md93pdothrxt3xpm3
title: Mavor2016
desc: ''
updated: 1796458110700
created: 1796458110700
---

## 2026.12.05 - Dev build and verification (DmsUbiquitinMavor2016Dataset)

Build: slurm job 8462, 7,007 records (released 7,980 matrix cells, 973 `--` cells with no fitness value; DMSO 1,449, caffeine 1,405, DTT 1,401, HU 1,389, MG132 1,363). Store: `data/torchcell/dms_ubiquitin_mavor2016`, about 0.029 GB. Family runner `dms_ubiquitin_mavor2016` (`ENVIRONMENT_RESPONSE_DATASETS`): PASS.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 7007 records validated |
| L1 | count | observed 7007, expected 7007 |
| L1 | pair_uniqueness | 7007 unique (study, strain, condition) |
| L1 | provenance_gaps | 34,901 documented gaps over 7007 records |
| L2 | value_fidelity | 7007 values checked |
| L2 | se_nonnegative, interval_orientation, uncertainty_sanity | 0 values, none violating |
| L3 | measurement_type_consistent | relative_fitness |
| L3 | reference_zero | reference response 0 for all 7007 |
| L3 | environment_perturbed | 7007 of 7007 |
| L3 | compound_identity, media_compound_identity, media_membership | pass |
| L1 | canonical_gene_names (finding) | 1 systematic name not the genome's current name |
| L4 | gene_containment_sgd (finding) | 0 of 1 measured genes S288C reference (the plasmid-borne `ubiquitin`) |
| L4 | current_genome_genes (finding) | ubiquitin x7007 absent from the current genome |

The genome-reference rows are findings, reported and never gated.

## 2026.12.05 - Independent review

Recount from the pinned mirror files (`code/*_floored.csv`, `code/*_stdev.csv`): 5 x 1,596 = 7,980 fitness cells, 7,007 with a value (DMSO 1,449; caffeine 1,405; DTT 1,401; HU 1,389; MG132 1,363), 973 `--` cells. The SD matrices carry 6,262 valued cells, every one on a row whose fitness is valued; the row labels of each fitness and SD pair agree in order. Rebuild (slurm job 8465, `--retire-existing --verify`) stores 7,007 records; the family runner passes, with the genome-reference rows as findings.

The SD hold-out was justified as undefined by the paper and the top-level README. The module README the top-level README points to defines it: `04_create_matrix/README.md` at commit `f7728d7b3db0eeba948edaf153023619c9e3acec` (sha256 `dc31fd9181aaf3af1f661a1602e3028f0b870bc976107fbbd145ce154a7e9342`) says the script "calculates the standard devation of the barcodes mapping to a given amino acid substitution", and `heatmap_BCs.py` (sha256 `8dd2d8e0c160f61581107ff6ceff10b0437fc8acb0069e180dcf37657d868b51`) computes it as `np.std` (divisor n). The hold-out stands: the per-substitution barcode count is not released, `DMSO_mean_stdev.csv` combines the three replicates in a way nothing describes, and `sample_sd` would divide by `n_samples` (the replicate count, 3 for DMSO) and derive a false SE. The loader docstring and the gap note now say this. Follow-up for the owner: whether an additive `UncertaintyType` member for a barcode-level dispersion with an unreleased count should carry these 6,262 values.
