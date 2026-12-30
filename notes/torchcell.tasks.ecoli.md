---
id: asik4glupp26uzfij46cyqh
title: Ecoli
desc: ''
updated: 1795561775086
created: 1795561775086
---

## 2026.11.24 - The four E. coli tasks

`ECOLI_TASKS` pins dataset, assembly set and label for Campos 2018 growth and imaging, Babu 2014 and Fuhrer 2017. `match_records` resolves each record's genes against the genome; a record is a sample when it perturbs the task's number of genes and each resolves to a protein-coding gene (3,573, 3,573, 40,658 and 3,624 samples; 91, 91, 2,047 and 182 excluded records, one build on GilaHyper, 2026-11-24). `load_task` attaches the split files in `torchcell/tasks/data`, checked against `SPLIT_SHA256`.

## 2026.12.29 - Twelve more tasks: the datasets experiment 052 trains on

`ECOLI_TASKS` now pins 16 tasks. The 12 added here cover every dataset experiment 052
uses that had no task: Rapp 2026 CRISPRi (untargeted metabolome, growth AUC, targeted
metabolome), Wang 2018 pooled CRISPRi fitness and Baba 2006 (growth yield and gene
essentiality). Built on GilaHyper, 2026-12-29, from the dev stores under
`$DATA_ROOT/data/torchcell/`.

### One task per condition

Two of those datasets measured every gene in several conditions: Wang 2018 in five
screens, Baba 2006 growth yield in three medium and time points. Each condition is its
own task, not a target column of one task, because a sample stays one record of the
dataset. That keeps `record_index`, the split files, the board's `record_id` and the
invariant that the samples built here equal the split file's rows all unchanged; the
alternative would make a sample a gene aggregated over several records and break every
one of them. The new machinery is two optional `TaskSpec` fields (`condition_from`,
`condition`) and `exclude_other_conditions`, which marks a record of another condition
ineligible with the reason naming both conditions.

### Two assembly sets in one dataset

`GrowthYieldBaba2006Dataset` names its strains by MG1655 b-number although the strains
derive from BW25113, so all 3,909 names resolve as `retired` against BW25113. `TaskSpec`
gained `records_assembly_set`: the assembly the records name, checked against
`reference_assembly_sets(dataset)`, while `assembly_set` stays the genome the identifiers
are in and the one `load_genome` fetches. `gene_namespace` pins the namespace the
perturbations carry (`ecoli_k12_mg1655_bnumber` or `ecoli_k12_bw25113_locus_tag`) and
`build_task` refuses a store whose records hold another one; a control record perturbs no
gene, so its joined namespace is empty and is not counted.

### Samples, targets and what was set aside

| Task | Samples | Targets | Set aside |
| :-- | --: | --: | :-- |
| `ecoli-metabolome-rapp2026` | 2,990 | 1,321 | 30 perturb no gene, 4 do not resolve |
| `ecoli-growth-auc-rapp2026` | 1,513 | 1 | 2 do not resolve |
| `ecoli-targeted-metabolome-rapp2026` | 476 | 339 | 5 perturb no gene, 1 does not resolve |
| `ecoli-crispri-fitness-wang2018-essentiality` | 4,037 | 1 | 15,700 other condition, 326 no protein, 85 multi-gene, 10 do not resolve |
| `ecoli-crispri-fitness-wang2018-auxotrophy` | 3,925 | 1 | 15,812 other condition, then as above |
| `ecoli-crispri-fitness-wang2018-trp-biosynthesis` | 3,925 | 1 | as auxotrophy |
| `ecoli-crispri-fitness-wang2018-furfural-tolerance` | 3,925 | 1 | as auxotrophy |
| `ecoli-crispri-fitness-wang2018-isobutanol-tolerance` | 3,925 | 1 | as auxotrophy |
| `ecoli-growth-yield-baba2006-lb-22h` | 3,762 | 1 | 7,523 other condition, 450 do not resolve |
| `ecoli-growth-yield-baba2006-mops-24h` | 3,762 | 1 | as LB 22 h |
| `ecoli-growth-yield-baba2006-mops-48h` | 3,761 | 1 | 7,524 other condition, 450 do not resolve |
| `ecoli-gene-essentiality-baba2006` | 4,010 | 1 binary | 278 do not resolve |

Each has the 14 split names of a single-gene task (`random_s0` to `random_s4`,
`seqid30_s0` to `s2`, `seqid50_s0` to `s2`, `position_s0` to `s2`), pinned in
`SPLIT_SHA256`.

### The four original split files were not rebuilt

The dev stores of the original four tasks have been rebuilt since their splits were
pinned: `ecoli_growth_rate_campos2018` now holds 4,024 records and its label moved from
`fitness` to `environment_response`, and the other three grew as well. Rebuilding their
split files would change the pinned sha256 and silently regress the benchmark, so
`build_splits.py --tasks` wrote only the 12 new ones and merged the summary. That drift
predates this change and is not addressed here.
