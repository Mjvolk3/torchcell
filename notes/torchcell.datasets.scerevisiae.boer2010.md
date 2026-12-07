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

## 2026.12.07 - Owner ruling: leu2 allele from the re-OCR

The owner ruled on the `leu2` glyph. A re-OCR of `paper.pdf` (MinerU 4.2.3, image OCR, 300 DPI) sits beside the original as `ocr/mineru-4.2.3-standard-ocr-dpi300/paper.md` (sha256 `23d2e419fec2eb7e2a03d4a66bb88586ac66f14ec6813380985a47c52bccb0b6`); line 43 reads "for leucine limitation, the leucine auxotroph DBY11167 (MATa leu2 $\Delta$ 1)". `SOURCED_VALUES["leu2_allele"]` quotes that line and is the only quote pinned to the re-OCR; every other paper quote stays on `paper.md` (sha256 `454e2a04...f701`).

- `identifier_kind` of the 20 leucine-limited records is now "gene symbol of the allele designation 'leu2Δ1' (Materials and Methods)".
- `released_kind` stays a typed gap, now `not_reported_by_primary` (as for `ura3-52`): the delta marks a deletion allele, and the paper does not state what it removes, which `ReleasedKind.deletion` ("the gene is deleted") would claim.
- Table S2 (`si4.xls`, `Raw_data` tab, 12 cultures by 125 compounds) stays held out under the ruling: `SOURCED_VALUES["table_s2_held_out"]` quotes the legend ("using yeast growing exponentially in glucose minimal media", `si/si2.md`), and `release_accounting.json` carries the 12 held-out profiles with the reason (no strain stated; constitution principle 2).

Rebuild: slurm job 8715 (`--retire-existing --verify`), 136 released Data Set 2 rows -> 136 stored records (96 DBY11069, 20 DBY11167, 20 DBY7284), 2,401 of 14,416 cells at the floor. Verification: slurm job 8716, `run_metabolite` for this store only, PASS; L0-L3 gates as in the 2026.12.04 table, the L4 Ohya containment (0.000 of 2 genes) a finding, not a gate.

| Source | Released | Stored | Reason |
| --- | --- | --- | --- |
| Data Set 2 (`si7.txt`) | 136 samples | 136 | none dropped |
| Table S2 (`si4.xls`, raw tab) | 12 cultures | 0 | the legend names no strain (principle 2) |
| Data Set 1 (`si6.txt`) | 25 conditions | 0 | median of eight ratios of stored samples, an aggregate |
| Table S3 (`si5.xls`) | 25 conditions | 0 | culture properties as average and SD, not metabolite levels |
