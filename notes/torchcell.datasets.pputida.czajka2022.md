---
id: jzx3yvumao8dbp5pambr1pw
title: Czajka2022
desc: ''
updated: 1797495452868
created: 1797495452868
---

## 2026.12.17 - Dev store build and L0-L4 verification

Build: slurm job 9869 (`gilahyper_build_dataset_lmdb.slurm`, `--retire-existing --verify`), 1 s, 3 records stored (WT, Eng, PSP net-flux maps), gene_set 15, 3 experiment references. Store: `/scratch/projects/torchcell-scratch/data/torchcell/flux_czajka2022` (about 0.0001 GB). Report: `preprocess/verification_report.json`.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 3 records validated |
| L1 | count | observed 3, expected 3 |
| L1 | one_record_per_released_table | strains Eng, PSP, WT |
| L2 | value_fidelity_to_released_tables | 916 stored values equal Tables S4-S6, 0 mismatched (net_flux/lower/upper/se) |
| L3 | flux_interval_and_gapped_reference | 0 best fits outside their bounds; 3 of 3 references carry the unreleased-map gap |
| L3 | provenance_audit | 12 values backed by verbatim quotes in paper.md |
| L4 | perturbed_locus_in_kt2440_annotation | 13 of 13 loci are KT2440 gene rows (finding, never a gate) |

Released rows: 3 flux tables; stored records: 3; difference 0. (Standard errors were revised on 2026.12.19 to be stored on `net_flux_se`, not ledgered; see the review section below.)

## 2026.12.18 - Owner ruling on the three text-layer cells

The MinerU text lost the wrapped second line of three cells of the row `CO2_unlabeled <-> CO2` in `si/si4.pdf`: Table S5 (page 35) Std Err (`220190`) and UB (`-124`), and Table S6 (page 40) Std Err (`186820`). The loader reads those three cells, and only those, from the embedded text layer of the sha256-pinned PDF (`93b859c2471c5b389ae17bd98a0ceefa315b2b13c546057d58bde68438a37128`) with `pdftotext -layout` (poppler 21.01.0), joining the two lines of each cell (`extract_co2_text_layer_cells` in `torchcell/datasets/pputida/czajka2022.py`). Every other value comes from the pinned MinerU text.

The basis is the owner's ruling of 2026-12-18, verbatim: "approve the pdftotext exception for czajka - I think we can build this in as extra verification and consensus layer."

It is a recorded exception for these three cells of this dataset. The pipeline rule "Do not read a PDF with another library" stays as written. The ruling quote and date are stored in the provenance block of `derived/co2_unlabeled_text_layer.json` in the raw mirror and in the retrieval record of `flux_manifest.json`.

## 2026.12.18 - Rebuild on the final loader

Slurm job 10757 (`--retire-existing --verify`), 10 s, COMPLETED: 3 records stored, 687 stored values equal Tables S4-S6 (0 mismatched), 0 best fits outside their bounds, 12 provenance quotes verified, 13 of 13 loci are KT2440 gene rows (finding only). Released rows 3, stored 3, difference 0. The L0-L4 table above is unchanged.

## 2026.12.19 - Independent review: two released values recovered from the ledger

Audited the branch against the five rules. The counts and the three quotes hold: released reactions WT 76 / Eng 76 / PSP 77 = 229, all stored with both bounds; 3 records = 3 released flux tables; the four sampled quotes (confidence level, temperature, 14-gene array, kanamycin sentence) are verbatim in the mirror. Two released values were being dropped, each with an additive remedy (schema change record `database/schema_changes/2026-12-18-flux-net-flux-se-and-ug-per-l.json`):

1. The released per-reaction **Std Err** column of Tables S4-S6 was kept only in `not_stored.json`, not on any record. It is a distinct released quantity, not derivable from the chi-square interval (CO2_unlabeled releases SE 220190 against a [-168, -124] interval), so by rule 1 ("uncertainty") and the #800 owner rule (a released flux quantity with no carrier gets a field, not a side ledger) it is now stored on a new additive `FluxPhenotype.net_flux_se`. The two Eng/PSP CO2_unlabeled SE cells recovered from the PDF text layer are stored with the rest of the column.
2. The PSP selection antibiotic **kanamycin (50 ug/L)**, released in the same sentence as the two stored inducers, was dropped because `ConcentrationUnit` had no ug/L member (the loader's own docstring already called it a `SmallMoleculePerturbation`). Added `ConcentrationUnit.ug_per_l` and store it on PSP's environment, verbatim on its released basis (De Chiara mg_N/L and Niu fold_change precedent).

Both are additive, need no owner sign-off (no supported query holds `FluxPhenotype` or these units), and move the served `FluxPhenotype` closure, so `rebuild_scope: full_kg_rebuild` and the PR carries `schema-breaking`.

Rebuild: slurm job 10760 (`--retire-existing --verify`), 10 s, COMPLETED. 3 records stored; L2 now 916 stored values equal Tables S4-S6 (229 reactions x net_flux/lower/upper/se, 0 mismatched); PSP carries 3 environment perturbations (arabinose, IPTG, kanamycin), WT and Eng carry 2; 13 of 13 loci are KT2440 gene rows (finding only). Released rows 3, stored 3, difference 0. Still NOT stored: the absolute-flux column (derived rescaling), the SSR goodness-of-fit rows (whole-fit diagnostic), and the gluconate / 2KG molar-yield table (a derived growth statistic for a possible future yield dataset, not a flux).
