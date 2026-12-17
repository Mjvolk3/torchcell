---
id: dii8kxe8fhyct7mx2epjqkw
title: Opgenorth2019
desc: ''
updated: 1797490505266
created: 1797490505266
---

## 2026.12.17 - Dev store build and L0-L4 verification

Build: slurm job 9855, `--retire-existing --verify`, store `dodecanol_titer_opgenorth2019` (4.0 MB on disk). Records stored: 952 of 952 released master cells.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 952 records validated |
| L1 | count | observed 952, expected 952 |
| L2 | value_fidelity | 952 values checked |
| L2 | uncertainty_nonnegative / se_is_the_uncertainty_over_sqrt_n | 0 values (no uncertainty released) |
| L3 | titer_unit_is_the_pinned_unit | g/L |
| L3 | uncertainty_is_typed_or_gapped, replicate_design_is_sourced_or_gapped | ok |
| L3 | heterologous_pathway_gene_counts | [1], as declared |
| L3 | replicate_id_names_one_replicate | 952 of 952 |
| L3 | product_is_the_declared_one | dodecan-1-ol, hexadecan-1-ol, octadecan-1-ol, tetradecan-1-ol |
| L3 | every_record_is_one_master_cell | 952 keys against 952 released cells |
| L3 | the_reference_titer_is_a_declared_absence | typed gap |
| L4 | stored_titer_is_the_master_cell | 952 agree within 1e-12 |
| L4 | perturbed_gene_containment_assembly | FINDING, not gated: 0.000 of 3 measured genes are loci of ecoli_K12_MG1655_ASM584v2 |

Verdict: PASS (1 genome-reference finding reported, not gated).

## 2026.12.17 - Review fix: hold out the external QC strain, rebuild

Independent review found the loader stamped a `fadE` host deletion plus a `UcFatB1`
heterologous pathway on the 17 `C0-S9017` cultures (68 records). The paper describes
`C0-S9017` / JBEI-9017 as an external cross-batch control, "a long-chain
alcohol-producing strain, JBEI-9017, studied by Haushalter et al." (ref 17), NOT one of
the engineered dodecanol designs (its `Pathway` code is 0 in the master, against 1-3 for
the designs). This paper states no host background and no pathway for it, and it is a
long-chain (not C12) producer with an orthogonal system, so both the `fadE` deletion and
the `UcFatB1` pathway were invented values the source contradicts. Per the lessons'
named-reason holdout for "an identity the release does not state," the 17 QC cultures are
now HELD OUT: their 68 released cells are counted in the release, left out of the store,
and proven absent by the verifier.

Recount (independent, from `code/EDD_Ajinomoto_Data.csv`): 238 cultures x 4 GC-MS
fatty alcohols = **952 released cells** (every alcohol column non-null for all 238
cultures). Held out: 17 `C0-` cultures x 4 = **68 cells**. Stored: 221 engineered
cultures x 4 = **884 records**.

Build: slurm job 9856, `--retire-existing --verify`, store
`dodecanol_titer_opgenorth2019`. Records stored: 884 of 952 released master cells (68 QC
cells held out).

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 884 records validated |
| L1 | count | observed 884, expected 884 |
| L2 | value_fidelity | 884 values checked |
| L3 | heterologous_pathway_gene_counts | [1], as declared |
| L3 | every_engineered_record_is_one_master_cell | 884 keys against 884 engineered released cells (952 released, 68 QC held out) |
| L3 | the_qc_strain_is_held_out_and_counted | 68 QC cells held out, 884 stored, summing to 952 with none lost |
| L3 | the_reference_titer_is_a_declared_absence | typed gap |
| L4 | stored_titer_is_the_master_cell | 884 agree within 1e-12 |
| L4 | perturbed_gene_containment_assembly | FINDING, not gated: 0.000 of 3 measured genes are loci of ecoli_K12_MG1655_ASM584v2 |

Verdict: PASS (1 genome-reference finding reported, not gated).

Not stored, each a different phenotype family (unchanged): HPLC organic acids / glucose,
OD600, targeted proteomics, predicted RBS strengths. Not a drop of this product-titer
dataset.
