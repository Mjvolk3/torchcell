---
id: 86lt9ajl3nmlzoh98qfzhen
title: Brettner2024
desc: ''
updated: 1796799978863
created: 1796799978863
---

## 2026.12.09 - Brettner 2024 SPLiT-seq: loader written, 963,434 barcode-combination records

Loader: `torchcell/datasets/scerevisiae/brettner2024.py` (`GrowthCurveSplitSeqBrettner2024Dataset`, dev store `data/torchcell/growth_curve_split_seq_brettner2024`). Source: Brettner L, Eder R, Schmidlin K, Geiler-Samerotte K. Yeast 41:242 (2024), doi 10.1002/yea.3927, citation key `brettnerUltraHighthroughputMassively2024`. Release: GEO GSE251966 (seven unfiltered STARsolo `UniqueAndMult-Uniform` matrices), OSF xh8s3 (analysis script, STARsolo whitelists), Supporting Information Table 2 (round-1 primers with `WellPosition`; owner deposit of 2026-12-08, copied into the raw mirror by `deposit_table_2` with its own `manual_browser` record).

### What a record is

One barcode combination (`round3_round2_round1`) with at least one count, in one sublibrary. It is not a called cell. The release is unfiltered and the authors' knee filter and round-1 merge (`round_one_bc_collapse`) are called in the analysis script and never defined, so nothing is filtered and nothing is collapsed. Each reverse-transcription well holds an oligo-dT and a random-hexamer primer with different barcodes ("well E1 mixed with A1, etc."), so one cell appears under two combinations; the record carries `round1_primer_wells`, `round1_primer_types` and `rt_wells` so they can be joined downstream.

The strain of a combination is read off its round-1 barcode: barcode to primer position (Table 2, checked equal to the OSF round-1 whitelist in order), primer to reverse-transcription well, well to sample (`#exp3` block of the script, stated twice and required to agree).

### Counts (counted from the pinned files)

| quantity | count |
|---|---|
| barcode columns, 7 matrices x 884,736 | 6,193,152 |
| columns with no count (never observed, not records) | 1,264,457 |
| columns with at least one count (released) | 4,928,695 |
| stored records | 963,434 |
| held out | 3,965,261 |

| held out (`HOLD_OUT_RULES` code) | count | reason |
|---|---|---|
| `exp1_two_species_per_well` | 1,934,776 | every well mixes diploid S. cerevisiae with C. albicans; the species of a combination is a computed call (`assign_cell_species`, undefined) the release does not carry |
| `exp2_two_species_per_well` | 760,541 | wells A1 to B12 of Experiment 2, the same mix |
| `exp2_two_strains_per_well` | 799,972 | wells C1 to D12 of Experiment 2 mix two haploid reporter strains |
| `exp3_strain_not_described` | 360,328 | samples s17 to s22 (`wtYFP`, `m3YFP`, `m4YFP`); the paper describes no such strains |
| `exp3_well_without_sample` | 109,644 | wells D9 to D12; the script assigns them no sample |

Every hold-out is an identity the release does not state (constitution principle 2). Stored records per sublibrary: exp3s1 459,691, exp3s2 503,743. Per strain: S288C (diploid) 453,169, BY4741 (haploid) 510,265. Per hours after inoculation: 17 h 273,708; 19 h 257,768; 21 h 212,019; 23 h 219,939. Per round-1 primer: dt(15)VN 477,197; random hexamer 486,237. The paper's 43,388 cells are the authors' filtered count and cannot be reproduced from the release.

Two references, one per strain: the strain's 17 h combinations pooled (unlisted, per the leaf's rule for a pool).

### Schema

New sibling leaf `SplitSeqExpressionPhenotype` with `SplitSeqExpressionExperiment` and `SplitSeqExpressionExperimentReference` (record `database/schema_changes/2026-12-09-splitseq-expression-sibling-leaf.json`, issue #1339): float UMI counts (a multi-mapping UMI is spread uniformly over its genes), keyed by barcode combination, with the round-1 read-out. The two droplet UMI leaves hold integers and one platform tag each.

### Typed gaps and follow-ups

- Culture temperature and oxygen regime of the 50 ml growth-curve culture are gaps: 30 C and shaking are stated for the 24 h culture the colonies were picked into, which is stored as the pre-culture.
- S288C mating type is a gap ("Diploid s288c" is all the Methods say); BY4741 alleles are the standard table pending Brachmann 1998.
- The MatrixMarket banner of the five exp1 and exp2 matrices says `integer` over fractional values; the banner is not read as the value type.
- Table 2's round-2 barcodes do not all match the OSF round-2 whitelist; round 2 does not name a sample, so it is not used. Round 1 and round 3 match exactly.
- The OCR of section 5.1.1 prints three cell densities for the four sampling times (one lost); no density is stored.
- Dev store size estimate: a slice store of 46,572 records measured 2,156 bytes per record (`du -sb processed`), so 963,434 records are about 2.1 GB.

## 2026.12.09 - Registered: verification family, adapter, node class

- Verification: new family `SPLITSEQ_EXPRESSION_DATASETS` in `torchcell/verification/runners.py` (`run_splitseq_expression`, entry `growth_curve_split_seq_brettner2024`, `expected_count` 963,434) on the verifier `torchcell/verification/splitseq_expression.py`. No existing family fits: the Drop-seq verifier re-reads Urbonaite's matrix and its cell fields. The verifier re-reads all seven matrices, classifies every column with the loader's `classify`, and compares each stored record with its released column. Besides the count it pins the released total (4,928,695) and the five held-out counts as literals (`release_accounting`), so stored plus held out is checked against the release at every build.
- Genome-reference rule: `feature_containment` is a report-class finding, never a gate. 5,995 of the 6,421 released feature names of Experiment 3 are SGD systematic names (0.93366; floor 0.93); the 426 others are rRNA, ncRNA and mitochondrial symbols (`ETS1-1`, `LSR1`, `Q0020`), stored as released.
- No paper statistic is re-derived at L4: the paper's 43,388 cells are the authors' filtered count and the filter is not released.
- Adapter: `GrowthCurveSplitSeqBrettner2024Adapter` (`torchcell/adapters/brettner2024_adapter.py`, conf `growth_curve_split_seq_brettner2024_adapter.yaml`). New BioCypher node class `splitseq expression phenotype` (`biocypher/config/torchcell_schema_config.yaml`), with `CellAdapter._splitseq_expression_phenotype_node` and its reference collector. A pooled reference lists no member, so its six per-combination list properties are absent (`None`), not the string `"null"`.
- `verify_build` added to the loader so `build_dataset_lmdb --verify` reaches the family.

## Dev build verification (slurm job 8973)

Store: `$DATA_ROOT/data/torchcell/growth_curve_split_seq_brettner2024` (2.1 GB). 963,434 records stored, 2 references; 4,928,695 released barcode combinations with a count, 3,965,261 held out under 5 stated rules. Verification PASSED; 0 genome-reference findings.

| Level | Check | Result |
|---|---|---|
| L0 | structural | ok: 963434 records, 2 references |
| L1 | count, combination_uniqueness, release_accounting, provenance_gaps, canonical_gene_names | ok |
| L2 | raw_pins, release_fidelity, reference_fidelity, release_totals, uncertainty_sanity | ok |
| L3 | measurement_type_consistent, feature_universe, conditions_documented, sourced_values, compound_identity, media_compound_identity, media_membership | ok |
| L4 | feature_containment (finding, not gate) | ok: 0.93366 of 6421 features are SGD systematic names; 426 non-SGD stored as released |

## 2026.12.09 - Independent review

- Recount (a script outside the loader: Table 2 read with openpyxl, the `#exp3` wells transcribed by hand from the OSF script, each GEO matrix read out of the tar): 6,193,152 barcode columns, 4,928,695 with a count, 963,434 stored (LMDB entries 963,434), held out exp1 1,934,776, exp2 two-species 760,541, exp2 two-strain 799,972, exp3 not described 360,328, exp3 no sample 109,644. Every number equals the release ledger.
- STARsolo joins the barcode string in whitelist order Round3, Round2, Round1 (`starsolo_bash.sh`), so the third part is the round-1 barcode, as the loader reads it.
- All 13 paper quotes, 8 script quotes and the Table 2 note are verbatim in their pinned files (paper.md sha256 `396ea684...`). The density value the OCR lost in 5.1.1 is not stored (the environment has no cell-density field), so it needs no re-OCR.
- Fixed: E741 in `experiments/database/scripts/brettner2024_release_inventory.py`. No loader change, so no rebuild.
