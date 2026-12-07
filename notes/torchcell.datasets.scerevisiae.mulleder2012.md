---
id: 6y72lsxmaavo71rmqqg49m5
title: Mulleder2012
desc: ''
updated: 1796431381898
created: 1796431381898
---

## 2026.12.04 - Dev store build and L0-L4 verification

Store: `AuxotrophyGrowthRateMulleder2012Dataset`, slurm job 8387, 32 records stored of 32 released growth rates (16 marker strains x 2 media). Supplementary Table 2 (hit list, no per-record value) is counted as released and not stored. Report: `$DATA_ROOT/data/torchcell/auxotrophy_growth_rate_mulleder2012/preprocess/verification_report.json`.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 32 records validated |
| L1 | count | observed 32, expected 32 |
| L1 | pair_uniqueness | 32 unique (study, strain, condition) |
| L1 | provenance_gaps | 80 documented gaps over 32/32 records |
| L2 | value_fidelity, se_nonnegative | 32 values checked |
| L2 | interval_orientation, uncertainty_sanity | pass, no zero dispersion |
| L3 | measurement_type, reference_zero, environment_perturbed | pass (16 unedited base-condition records, as declared) |
| L3 | compound_identity, media_compound_identity, media_membership | pass |
| L1 | canonical_gene_names (finding) | 4 systematic names not current; reported, not gated |
| L4 | gene_containment_sgd (finding) | 0 of 4 markers are S288C reference genes (his3, leu2, met15, ura3 are marker alleles); reported, not gated |
| L4 | current_genome_genes (finding) | 4 names absent over 30 records; reported, not gated |

## 2026.12.04 - Independent review

Checked against the code, the pinned files and the PDF page images (read by eye for this check only; the loader reads the MinerU text).

- Counts: Supplementary Table 1 has 16 data rows x 2 media = 32 released growth rates. The dev LMDB holds 32 entries, and `dropped_records.json` reads source 45, kept 32, dropped 13 (the 13 Supplementary Table 2 genes). All 16 rows of the OCR table match SI page 3 cell for cell, so no row is shifted.
- Quotes found verbatim in the mirror: the `(n=5)` caption sentence and the grofit sentence in `si/si1.md`, and the Fig. 1a legend, the marker-combination sentence and the `S228c (MATa)` sentence in `paper.md` (sha256 `6c416dcf...`).
- No annotation is consulted; each genotype is the released marker label.
- Open, owner decision 1 (OCR loss): SI page 5 prints the CSM (-Ade-His-Leu-Trp-Ura), MPBio 4550-122, as nine rows: 50 mg/l L-arginine HCl, 80 mg/l L-aspartic acid, 50 mg/l L-isoleucine, 50 mg/l L-lysine HCl, 20 mg/l L-methionine, 50 mg/l L-phenylalanine, 100 mg/l L-threonine, 50 mg/l L-tyrosine, 140 mg/l L-valine. The MinerU text `si/si1.md` has these as empty cells and also merges the tryptophan row (Sigma T0254) into the CSM line, so the SC medium stores the CSM as `composition_deferred`. Storing the full SC recipe needs a re-OCR of `si/si1.pdf` that recovers these rows.
- Open, owner decision 2 (held-out rows): the 13 Supplementary Table 2 genes (Tet-OFF strains whose doxycycline lethality was rescued by pHLUM) are counted as released and not stored. Their genes are released as symbols, and `ReleasedKind` has no promoter-replacement member.
- Follow-up (source inconsistency): the main text gives the µmax range as 0.125 +/- 0.003 (leu2D) to 0.207 +/- 0.007 (ura3Δ his3Δ). Those are SC column values, but the Fig. 1a legend says panel a is growth "in the matching synthetic minimal media" with its values in Supplementary Table 1. The loader stores both columns under the table's own labels. The per-strain SM composition rests on the wording of the Fig. 1a and 1b legends.

## 2026.12.07 - Owner ruling carried out: CSM rows and Table 2 reason

- CSM composition: a versioned re-OCR of `si/si1.pdf` (MinerU 4.2.3, image OCR, 300 DPI) at `ocr/mineru-4.2.3-standard-ocr-dpi300/si/si1.md` in the library mirror (sha256 `d8c84548...`) recovers the nine rows. Each was checked against the run's `si1_middle.json` table block and its table crop `images/si1/page_4_table_2.jpg`: 50 mg/l L-arginine HCl, 80 L-aspartic Acid, 50 L-isoleucine, 50 L-lysine HCl, 20 L-methionine, 50 L-phenylalanine, 100 L-threonine, 50 L-tyrosine, 140 L-valine, and the mixture row MPBio 4550-122. The loader quotes that file for these ten values only (`_CSM_HEADER`, `CSM_ROWS`); every other quote stays on the original `si/si1.md`. The SC medium now stores the nine constituents as `defined` components (the deferred CSM component is gone); the two HCl salts are stored as printed and carry an `inchikey` gap rather than the free base's key.
- Tryptophan: the crop shows 40 mg/l belongs to tryptophan (Sigma T0254) alone, as stored.
- Table 2 (13 rows) stays held out, under the renamed rule `supplementary_table_2_host_genotype_not_stated`. Neither `paper.md` nor `si/si1.md` states the Tet-OFF collection's markers or promoter construct; both cite Mnaimneh et al. 2004 (Cell 118, 31-44), which is not mirrored, and the screen's subject is which markers pHLUM complements. The earlier reason (no `ReleasedKind` member, owner decision) is withdrawn: an additive member would not supply the missing background genotype.
- Rebuild: slurm job 8726 (`--retire-existing --verify`), 32 records; family verification job 8727 matches the 2026.12.04 table except provenance gaps 112 over 32/32 records (32 new `inchikey` gaps from the two salts) and `media_compound_identity` 240 identified, 48 gapped (3 distinct: adenine hemisulfate, L-arginine HCl, L-lysine HCl). Drop log: source 45, kept 32, dropped 13.
