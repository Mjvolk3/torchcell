---
id: 4k98546z9yf9wfvpgh25s28
title: Kuroda2019
desc: ''
updated: 1796470359600
created: 1796470359600
---

## 2026.12.05 - Loader for the isobutanol tolerance screen

Kuroda 2019 (Cell Syst 9:534, doi:10.1016/j.cels.2019.10.006, citation key `kurodaCriticalRolesPentose2019`). Loader: `torchcell/datasets/scerevisiae/kuroda2019.py`. Every count below is asserted against the deposited files by `tests/torchcell/datasets/scerevisiae/test_kuroda2019.py::test_the_deposited_release_reads_and_reproduces_the_papers_counts` (run with `--data`).

### Released cells and stored records

| Source | Rows | Cells per row | Records | Class |
|---|---|---|---|---|
| Table S2, Sensitive + Normal + Tolerant + BY4741/WT | 4,227 | 1 tolerance factor | 4,227 | `ToleranceFactorKuroda2019Dataset` |
| Table S1 (wild type, 5 isobutanol doses + 8% ethanol) | 6 | 1 tolerance factor | 6 | `ToleranceFactorKuroda2019Dataset` |
| Table S3 (164 sensitive strains) | 164 | 3 tolerance factors | 492 | `ToleranceFactorKuroda2019Dataset` |
| Table S4 (36 tolerant strains) | 36 | 3 tolerance factors | 108 | `ToleranceFactorKuroda2019Dataset` |
| Table S2, all five blocks (N.D. included) | 4,451 | 2 OD600 readings | 8,902 | `OpticalDensityKuroda2019Dataset` |

4,833 tolerance-factor records and 8,902 OD600 records, 13,735 in all, one per released cell. Nothing is dropped, collapsed or deduplicated.

### Held out, for the owner

- Table S6 (`si/si3.xlsx`): RNA-seq of wild type and gln3 deletion with and without 1.3% isobutanol, 8 samples (2 strains x 2 conditions x 2 replicates) x 6,532 genes, released as FPKM + 1 with Cuffdiff contrasts. `RNASeqExpressionPhenotype` stores TPM, a different quantity, so storing these 8 sample records needs a schema decision (an FPKM carrier). Not stored by this loader.

### What the release looks like

- Table S2 is one sheet with five side-by-side blocks. The `N.D.` block (224 rows, OD600 at 0% under 0.5) releases both readings and no tolerance factor; the readings are stored and the block is the `not_determined` call on the 1.4% reading.
- 26 of the 4,450 strain rows carry a name cell that is not a systematic name (`YMROB4W`, `VER093C-A`, `YJR044C6`, `YJR033c`). The release writes them that way. They are stored verbatim on `ReleasedIdentifierPerturbation`; nothing is corrected. Follow-up for modeling time: most are one-glyph misreadings of a real ORF.
- 45 ORF cells occur in two rows with different readings (for example `YDR512C` in `Sensitive` rows 107 and 910). Both rows are stored; `replicate_id` is the row's block and spreadsheet row.
- Tables S1, S3 and S4 exist only in the supplemental PDF and are read from the pinned MinerU OCR `si/si1.md`. The OCR is checked against the paper: 164 rows in ascending order with 46 hypersensitive, 36 rows in descending order with 6 hypertolerant, and the wild-type factors 0.38, 0.19 and 0.11 the Methods quote. The gray shading that marks hypersensitive and hypertolerant strains is not in the OCR and is not stored.
- The wild type's factor at 1.4% isobutanol is released twice, as 0.38 in Table S1 and as 0.3761037219179613 in Table S2; both are stored, under different `screen_id`.
- Table S1 has no 9% ethanol row, so the wild type has no released factor for the Table S4 ethanol condition.

### Sourcing notes

- `n_samples`: a Table S2 cell is one well (each pre-culture went into one well with isobutanol and one without). Tables S3 and S4 carry `n_samples=3` from the Methods' "(n = 3)" for the repeated second screen; the tables do not name the statistic over the three and release no dispersion (typed gaps). Table S1 states no count (typed gap).
- Medium: the shared `media.SC` restated with this paper's sentence. Table S8 prints the in-house recipe in mg/L per component; the shared object's components carry no amounts, so those numbers are not on the record. Follow-up: a Kuroda-specific SC object with the Table S8 amounts.
- Ethanol doses are basis-free percent (the paper gives no v/v or w/v for ethanol); isobutanol is percent v/v as stated.
- The OCR writes the degree sign as the control character U+0001 and the micro sign as "m"; the quotes keep the bytes as they are.

## 2026.12.05 - Dev store build and L0-L4 verification

Built under slurm (jobs 8510, 8511, `--retire-existing --verify`); reports from the environment-response family runner (`verify_environment_response_entry`), written to each store's `preprocess/verification_report.json`.

| Level | Rule | ToleranceFactorKuroda2019Dataset (4,833 records) | OpticalDensityKuroda2019Dataset (8,902 records) |
| --- | --- | --- | --- |
| L0 | structural | pass, 4833 validated | pass, 8902 validated |
| L1 | count / pair uniqueness | 4833 = expected, all unique | 8902 = expected, all unique |
| L1 | provenance gaps | documented, 2 deferred (barcode, downtag_barcode) | same |
| L2 | value fidelity | 4833 checked | 8902 checked |
| L3 | measurement type, reference, environment, compound, media | pass (condition_growth_ratio, reference == 1) | pass (optical_density, absolute rule) |
| L4 | gene_containment_sgd | 0.983 of 4192 genes (finding class) | 0.984 of 4405 genes (finding class) |
| L1/L4 | canonical_gene_names, current_genome_genes | reported, not gated: 70 names absent from current genome over 72 records | reported, not gated: 71 names over 148 records |

Total stored: 13,735 records. No record is dropped for failing to resolve against the genome.

## 2026.12.05 - Independent review

- Recount from the deposit: Table S2 `si/si2.xlsx` has 1,025 + 2,684 + 517 + 1 + 224 = 4,451 rows; 4,227 x 3 + 224 x 2 = 13,129 cells. The OCR `si/si1.md` carries Table S1 (6 factors), Table S3 (164 rows x 3) and Table S4 (36 rows x 3) = 606 cells. Released per-record cells 13,735; stored 4,833 + 8,902 = 13,735; difference 0.
- The 26 non-systematic name cells (`VBR285W`, `YFLOOIW`, `YJR033c`, ...) are in the workbook as listed; the loader does not rewrite them.
- Held out, unchanged: Table S6 `si/si3.xlsx`, 8 replicate RNA-seq samples x 6,532 genes (52,256 FPKM cells; earlier text said 6,531), FPKM + 1 ("To avoid infinite fold changes, a value of one was added to all the FPKM values."). The served `RNASeqExpressionPhenotype` stores TPM; an FPKM carrier is an owner decision.
- Fixed: Table S4 records take `n_samples` from the tolerant screen's "(n = 3)" sentence instead of the sensitive screen's (value unchanged).
- All 27 `SourcedValue` quotes found verbatim in `paper.md` / `si/si1.md` at the pinned sha256.
- Rebuilt under slurm (jobs 8512, 8513, `--retire-existing --verify`): 4,833 and 8,902 records. The family runner, rerun under `srun`, passes both stores; `canonical_gene_names` and `current_genome_genes` (70 and 71 names) are listed as findings, not gates.
