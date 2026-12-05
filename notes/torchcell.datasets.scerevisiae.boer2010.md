---
id: 96r2ntfnje1e0e20x7zd37o
title: Boer2010
desc: ''
updated: 1796439777907
created: 1796439777907
---

## 2026.12.04 - Dev store build and L0-L4 verification

Build: slurm job 8406, `MetabolomeBoer2010Dataset`, 136 released rows -> 136 stored records (104 experimental, 32 reference), 0.0016 GB. Verification: slurm job 8407, family runner `run_metabolite`, PASS.

| Level | Rule | Class | Result |
| --- | --- | --- | --- |
| L0 | structural | gate | 136 records validated |
| L1 | count | gate | observed 136, expected 136 |
| L1 | genotype_uniqueness | gate | 136 unique (strain, protocol) pairs, one record per released replicate |
| L2 | value_fidelity | gate | 14416 values checked |
| L2 | se_nonnegative | gate | 0 values checked |
| L3 | reference_finite | gate | finite and key-subset for all 14416 values |
| L3 | measurement_type_consistent | gate | 2 protocol measurement types, each reference on its own protocol |
| L4 | gene_containment_scmd_ohya2005 | finding (report) | 0.000 of 2 deletion genes in Ohya (>= 0.9); reported, not gated |

Report: `/scratch/projects/torchcell-scratch/data/torchcell/metabolome_boer2010/preprocess/verification_report.json`

## 2026.12.04 - Independent review

Recount from `si/si7.txt` (sha256 `9104f7fa...e6c`, 137 lines, CRLF): 136 sample rows by 106 metabolite columns, 14,416 cells, 2,401 at the floor of 300; 104 `exp` and 32 `ref` rows; every `(Month, Which, Method)` reference key holds exactly two rows (16 keys). The dev store holds 136 LMDB entries, and every stored `metabolite_level`, `replicate_id` and `dilution_rate_per_hour` equals its released cell (0 mismatches over all 136 rows). Every `SOURCED_VALUES`, Table S4 and vitamins quote is a verbatim substring of `paper.md` (sha256 `454e2a04...f701`) or `si/si2.md` (sha256 `c257fdf9...b138`).

What the release carries that is not stored:

| Source | Released | Stored | Reason |
| --- | --- | --- | --- |
| Data Set 2 (`si7.txt`) | 136 samples | 136 | none dropped |
| Table S2 (`si4.xls`, raw tab) | 12 cultures (3 per harvest x solvent condition) by 125 compounds | 0 | the legend says "yeast growing exponentially in glucose minimal media" and names no strain; owner decision |
| Data Set 1 (`si6.txt`) | 25 conditions | 0 | median of eight ratios of stored samples, an aggregate |
| Table S3 (`si5.xls`) | 25 conditions | 0 | culture properties as average and SD, not metabolite levels |

Fixed: the candidate-table edit changed `genotypes_n` (1 to 3) and wrote the allele `leu2-delta1`, which reads back the glyph the OCR lost. It now only appends the strain names the paper states to the genotype text; G2 still names `S288C`.

Open for the owner: `paper.md` replaced the symbol-font glyph in `leu2`, 0x08, `1` (DBY11167), so the `released_kind` of the 20 leucine-limited records is a `deferred_pending_source_review` gap until `paper.pdf` is re-OCR'd with symbol glyphs kept.
