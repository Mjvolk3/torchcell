---
id: gfcc8fs7m11rp2cgwta4boq
title: Flynn2020
desc: ''
updated: 1796458883849
created: 1796458883849
---

## 2026.12.05 - Dev build and verification (DmsHsp90Flynn2020Dataset)

Built under slurm job 8467 (`--retire-existing --verify`), 102259 records stored, 806 MB on disk. Family-runner verification (environment-response family, job 8468): PASS. Report: `/scratch/projects/torchcell-scratch/data/torchcell/dms_hsp90_flynn2020/preprocess/verification_report.json`.

The raw-mirror manifest carried a hand-written `retrieval.command` field that `RetrievalRecord` forbids (`extra="forbid"`), so the loader's `load_manifest` failed in job 8466. The field was dropped from the mirror manifest (original kept in the scratch directory); file sha256 pins are unchanged.

| Level | Rule | Result | Class |
|---|---|---|---|
| L0 | structural | 102259 records validated | gate |
| L1 | count | observed 102259, expected 102259 | gate |
| L1 | pair_uniqueness | 102259 unique (study, strain, condition) | gate |
| L1 | provenance_gaps | 204518 documented gaps over 102259 records | gate |
| L2 | value_fidelity | 102259 values checked | gate |
| L2 | se_nonnegative / interval_orientation / uncertainty_sanity | 0 checked (no uncertainty released) | gate |
| L3 | measurement_type_consistent | single type `relative_fitness` | gate |
| L3 | reference_zero | reference response 0 for all records | gate |
| L3 | environment_perturbed | 29208 of 102259 carry no environmental edit, as declared | gate |
| L3 | compound_identity, media_compound_identity, media_membership | pass | gate |
| L1 | canonical_gene_names | 2 systematic names not current; 2 common names resolve to another gene | finding |
| L1 | construct_placement_states | 204518 additions composition-only with typed gap | finding |
| L4 | gene_containment_sgd | 0.000 of 2 measured genes are S288C reference genes | finding |
| L4 | current_genome_genes | hsc82 x102259, hsp82 x306777 absent from current genome | finding |

Genome-reference rules are findings, never gates.

## 2026.12.05 - Independent review

Recount from the raw mirror (`si/si1.xlsx`, `si/si3.xlsx`, sheet `Selection coefficients`): 14,868 variant rows per workbook (positions 2-709, 21 residues each, unique identities), 104,076 value cells across the seven `s (...)` columns, 102,259 numeric and 1,817 holding `' --'`. No data row sits below the first empty row; the only cells outside the identity and value columns are eight `COUNTIF` formula cells in `si3.xlsx` columns X and Y. The dev LMDB holds 102,259 entries, so released numeric cells = stored records, and the 1,817 difference is cells with no released value, counted in `preprocess/dropped_records.json`.

The other figure source-data workbooks hold no record the loader misses, checked cell for cell by `experiments/database/scripts/flynn2020_derived_workbooks.py`:

| Workbook | Content | Rows | Differ from si1/si3 |
|---|---|---|---|
| `si5.xlsx` (Figure 4) | ts mutants, `s (Standard rep 1)` and `s (37°C)` | 663 | 0 |
| `si6.xlsx` (Figure 5) | sheets `37C` and `Diamide` | 465, 353 | 0 |
| `si7.xlsx` (Figure 6) | per-variant `s` in all six conditions | 1,750 | 0 |
| `si2.xlsx` (Figure 1-source data 2) | per-position average `s`, standard rep 1 | 708 | derived average |
| `si4.xlsx` (Figure 3) | per-position average `s` relative to standard | 708 | derived average |
| `si9.xlsx` | oligo names and sequences | 55 | not a phenotype |

Quotes re-read verbatim in `paper.md` (sha256 `ff771c55...`): the six-condition sentence, the `technical duplicates` sentence and the DBY288 genotype sentence.

Follow-up for the owner, not a record field: the DBY288 markers (`can1-100 ade2-1 his3-11,15 leu2-3, 12 trp1-1, ura3-1`) are the W303 marker set. Hypothesis (unverified, the paper names no parent strain): DBY288 is W303-derived, in which case the S288C R64 assembly on the reference is a nearby rather than an exact host genome. The genomes tier has no W303 assembly.
