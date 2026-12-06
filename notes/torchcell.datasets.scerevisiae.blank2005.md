---
id: bayhu1nu0iq99rgv9zpf7gs
title: Blank2005
desc: ''
updated: 1796248493719
created: 1796248493719
---

## 2026.12.02 - Dev build and L0-L4 verification (FluxBlank2005Dataset)

Build: slurm job 8298, `--retire-existing --verify`. Released flux-map sheets 37, stored records 37, stored fluxes 1258. Not stored (typed, counted): 297 RATIOS rows, 1110 METABOLITE BALANCES rows, 37 extracellular-flux cells (no served phenotype class holds them); see `preprocess/not_stored.json`.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 37 records validated |
| L1 | one_record_per_released_sheet | 37 records; none off the roster |
| L2 | value_fidelity_to_workbook | 3774 stored values equal the workbook |
| L3 | flux_type_level_gap_and_ho_reference | 0 records without the confidence-level gap; 0 references off the HO map |
| L3 | provenance_audit, sol2_orf_sourced_from_additional_file_1 | verbatim quotes found; sha256 ok |
| L4 | deleted_gene_containment_sgd (finding, not a gate) | 37 of 37 ORFs are S288C R64 gene names |

Report: `/scratch/projects/torchcell-scratch/data/torchcell/flux_blank2005/preprocess/verification_report.json`

## 2026.12.02 - Independent review: counts and follow-ups

Recounted on the pinned `13059_2005_1084_MOESM3_ESM.xls` (sha256 `1586f37c...a79a780`) with a separate reader, not the loader's: 37 sheets, 34 numeric Flux/Error rows each (1,258 fluxes, 10 negative, every Error positive). The dev store holds 37 records and 1,258 fluxes. Released flux maps 37, stored 37, difference 0.

What the workbook carries that no record holds, every count measured on the file:

| Block | Count | Why not stored |
|---|---|---|
| RATIOS rows (fitted ratio, METAFoR ratio, METAFoR error) | 297 (8 per sheet, 9 in MLS1) | no served phenotype class holds a flux ratio |
| METABOLITE BALANCES rows | 1,110 (30 per sheet) | fit residuals and biomass requirements, not fluxes |
| `Extracellular fluxes` cells (growth rate, uptake and secretion rates with errors) | 37 | one free-text cell per sheet; no served class holds a specific exchange rate with its error |
| `PO:` cells | 37 | a model parameter, not a measurement |
| cells right of column F | 35 | MDH1's 33 fluxes as percent of glucose uptake, one cell each in RPE1 and HO |

Follow-ups for the owner, none of which drops a record:

- The released `Error (mmol/gh)` is stored as `net_flux_lower`/`net_flux_upper` = flux -/+ Error with `confidence_level` a typed gap, because `FluxPhenotype` has no symmetric-error field. A verbatim `net_flux_error` leaf would be an additive change to a served class.
- Sheets `PCK1` and `SDH1` print the same `File:` id (`LB587`) and the same 34 fluxes and errors. Both are stored as released. Their growth rate (0.293 against 0.405 on `HO`, ratio 0.72) matches Table 1's sdh1 fitness, not pck1's (1). Hypothesis (untested): the `PCK1` sheet is a copy of the sdh1 report.
- `HO`'s stored ORF `YDL227C` is not printed by the paper or the release; it is recorded as a `gene_symbol` derivation of the released sheet name, as Kuzmin 2020's `HO_SYSTEMATIC_NAME` does. `SOL2` is stored as `YCR073W-A` from Additional data file 1, since Table 1 prints the retired `YCRX13W`.
- The growth rates and exchange rates in the extracellular cells, and Table 1's fitness values, could form a separate growth-rate dataset; that is a scope decision.
