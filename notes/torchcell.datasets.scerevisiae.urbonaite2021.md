---
id: 4fpg44zk5x4rdzxd30lm6tg
title: Urbonaite2021
desc: ''
updated: 1796018216740
created: 1796018216740
---

## 2026.11.29 - Urbonaite 2021 yeastDrop-Seq: 844 single-cell records, loader written

Loader: `torchcell/datasets/scerevisiae/urbonaite2021.py` (`DrugTreatmentDropSeqUrbonaite2021Dataset`, dev store `data/torchcell/drug_treatment_dropseq_urbonaite2021`). Source: Urbonaite G, Lee JTH, Liu P, Parada GE, Hemberg M, Acar M. Commun Biol 2021;4:822, doi:10.1038/s42003-021-02320-w, citation key `urbonaiteYeastoptimizedSinglecellTranscriptomics2021`, GEO GSE165686. Verifier: `torchcell/verification/dropseq_expression.py`. Adapter: `torchcell/adapters/urbonaite2021_adapter.py`. Release inventory: `experiments/database/scripts/urbonaite2021_release_inventory.py`. The dev store has not been built under slurm yet; the counts below were measured on the pinned raw bytes by the loader's `read_release` and on a throwaway build under `/tmp`.

### Counts

| quantity | released | stored | difference |
|---|---|---|---|
| cells (matrix columns, metadata rows) | 844 | 844 records | 0 |
| nonzero matrix entries | 460,503 | 460,503 `dropseq_umi_count` keys | 0 |
| UMIs | 910,561 | 910,561 | 0 |
| features | 4,777 | 4,777 (the pinned universe) | 0 |
| cells per sample | DMSO 233, Guanine 258, MPA 85, Guanine_MPA 268 | the same | 0 |
| metadata analysis columns | 7 columns x 844 rows | 0 in records, all in `preprocess/data.csv` | see below |

One reference: the 233 DMSO cells summed (311,199 UMIs over 3,500 detected features). The 233 cells are also records.

### What the release carries that the records do not

- `sc3_8_clusters`, `sc3_4_clusters`, `PC_1`, `PC_2`, `PC_3`, `UMAP_1`, `UMAP_2` (844 values each): the authors' clustering and embedding of the same counts. They are analysis outputs, not measurements, and no schema field holds them. The loader writes them per cell to `preprocess/data.csv`.
- Nothing else. No cell is refused, pooled or filtered. The paper counts 12 conserved doublets among the 844 cells ("identified by the four methods was 12 out of 844") and the release does not flag which; all 844 are stored as released.

### Schema

Drop-seq is not 10x Chromium, and `SingleCellExpressionPhenotype` pins its one tag to the 10x measurement, so the records use a sibling leaf, `DropSeqExpressionPhenotype` (label field and `measurement_type` both `dropseq_umi_count`; the label has its own name so the graph node class maps to this leaf alone), and the pair `DropSeqExpressionExperiment` / `DropSeqExpressionExperimentReference`. Additive; record `database/schema_changes/2026-11-29-dropseq-expression-sibling-leaf.json`. The impact tool reports `full_kg_rebuild` because the five union and map bindings gain a member and 22 served loaders hold those bindings in their closure.

### Sourced values and typed gaps

- Background: "Yeast cells with BY4741 genetic background (MATa his3Δ1 leu2Δ0 met15Δ0 ura3Δ0)" (Methods, `paper.md` sha256 `dc8c798a...`). Every allele is sourced to that sentence.
- Conditions, as the Methods print them: (i) 10 uM DMSO; (ii) 10 uM DMSO and 10 uM mycophenolic acid; (iii) 10 uM DMSO, 10 uM guanine and 10 uM mycophenolic acid; (iv) 10 uM guanine. Condition (iv) names no DMSO, and none is stored for it. DMSO is stored as a 10 uM small-molecule perturbation because that is how the paper states it; it is never inferred to be a solvent.
- Medium: "CSM minimal media containing 2% glucose", 10 mL, 18 h. No recipe is printed. The record keeps the paper's token as the medium name on the library `SC` composition (`base_medium` `SC`), which is the library's reading of a minimal medium with the CSM supplement. Follow-up: the minimal base is not named by the paper, so the SC composition is the library's and not a statement of this paper.
- Typed gaps (`not_reported_by_primary`): growth temperature (the only temperature in the paper is the 30 C droplet incubation), oxygen regime, pre-culture.
- Features are stored under the released names, a mix of ORF systematic names, non-coding RNA symbols and tRNA names. The verifier reports 4,732 of 4,777 as SGD systematic names (`feature_containment`, a report-class finding). Reads were aligned to Ensembl R64-1-1; the records pin the R64-4-1 assembly set the genomes tier holds.

### Verifier, throwaway build

All gate rules passed on a `/tmp` build of the real mirror (L0 structural, L1 count 844 and cell uniqueness, L2 release fidelity, reference fidelity and release totals, L3 measurement type, feature universe, conditions, 30 sourced values, compound and media identity, L4 paper statistics). This is not the dev-store verification; that table is appended when the store is built under slurm.

## 2026.11.30 - Dev build verification (L0-L4)

Build: slurm job 8172, `DrugTreatmentDropSeqUrbonaite2021Dataset`, 844 stored records, 844 released cells, 0 differences, 1 reference (233 DMSO cells summed). Report: `/scratch/projects/torchcell-scratch/data/torchcell/drug_treatment_dropseq_urbonaite2021/preprocess/verification_report.json`. Verdict: PASS.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 844 records, 1 reference validated |
| L1 | count | observed 844, expected 844 |
| L1 | cell_uniqueness | one record per released (library, barcode) cell |
| L1 | provenance_gaps | 2532 documented gaps over 844/844 records, 0 deferred |
| L2 | release_fidelity | 844 records equal the released cell |
| L2 | reference_fidelity | one reference, 233 DMSO cells summed |
| L2 | release_totals | 460503 nonzero entries, 910561 UMIs, matches release |
| L2 | uncertainty_sanity | 0 labeled uncertainties, none zero |
| L3 | measurement_type_consistent | dropseq_umi_count |
| L3 | feature_universe | 4777 released features, every key inside |
| L3 | conditions_documented | 4 environments |
| L3 | sourced_values | 30 audited against the mirror |
| L3 | compound_identity / media_compound_identity / media_membership | pass |
| L4 | paper_statistics | cells per sample, mean UMIs and features per cell match the paper |
| report | feature_containment | 0.99058 of 4777 are SGD systematic names; 45 stored as released |

## 2026.11.30 - Independent review

An independent review of the branch against `origin/main` found no violation, and nothing in the loader changed.

- **Recount from the raw bytes**, done with a separate script and without the loader: 4,777 feature rows, 844 barcode rows (all distinct), 844 metadata rows in barcode order, matrix `4777 844 460503` with 460,503 entries, no zero entry, 910,561 UMIs, every column holding at least one count. Per sample: DMSO 233, Guanine 258, MPA 85, Guanine_MPA 268, with mean UMIs per cell of 1335.62, 840.19, 1209.27 and 1044.05, and mean detected features of 618.63, 442.83, 553.94 and 578.46.
- **Store against release, cell by cell**: the dev LMDB read back through the dataset class gives 844 records and 844 distinct barcodes, none missing. Every record's `dropseq_umi_count` and library equal that cell's raw matrix column and metadata `sample`, with 0 mismatches. Every record sits in its sample's culture with the Methods' compounds at 10 uM. Released 844 cells, stored 844 records, difference 0.
- **Quotes**: all 13 `PAPER_QUOTES` are verbatim in `paper.md`, and its sha256 `dc8c798a...` equals the pin. The Methods passage "Cell growth conditions" was read in full for the background, the conditions and the duration.
- **SI combed for the three typed gaps.** The Supplementary Information was fetched from Springer ESM (`https://static-content.springer.com/esm/art%3A10.1038%2Fs42003-021-02320-w/MediaObjects/42003_2021_2320_MOESM1_ESM.pdf`, sha256 `7aa83b6f5bf21c6874605674b9db61c0600294724813ff95341e240f76d646f3`; the file-description PDF MOESM2 has sha256 `0db9eb86d63799069cae0318bf1c543bf5e339cada1c25cc106a745c16ecf523`). Neither file states a growth temperature, oxygen regime or pre-culture for the 18 h treatment cultures. The overnight culture in Supplementary Fig. 1 ("Cells were grown overnight in CSM media with 2% glucose to a density of 0.51 (OD600)") belongs to the cell-burst assay, not to the treatment cultures, so the gaps stand as `not_reported_by_primary`. The SI is not in the library mirror; the gaps' `looked_in` pins `paper.md` only.
- **Medium**: the library `SC` is sourced (Mormino 2022) as CSM 0.77 g/L + YNB w/o AA 6.9 g/L + glucose 20 g/L, which matches "CSM minimal media containing 2% glucose". The record's note says the composition is the library's.
- **Annotation never gates**: no loader path reads a genome or a synonym table. `feature_containment` and `canonical_gene_names` are `report`-class in the stored verification report.
- **Not covered by this dataset class (follow-up, not a dropped record).** The Methods report a population doubling time per condition from two OD600 readings over the 18 h ("the doubling time for MPA-treated cells was $1 8 7 . 8 \mathrm { m i n }$ , for DMSO-treated cells was $1 3 0 \mathrm { m i n }$ , for guanine-treated cells was $1 3 0 \mathrm { m i n }$ , and for GM-treated cells was $1 5 8 . 9 \mathrm { m i n }$"). These four values are a population growth measurement that is not part of the GEO release and are not single-cell expression. A doubling-time class for them would be a separate dataset. The Zenodo figure source data (doi 10.5281/zenodo.4767298) are likewise not consumed.
- **Open item for the PR stage**: `database/schema_changes/2026-11-29-dropseq-expression-sibling-leaf.json` has no `pr` set yet, so `test_records_carry_every_change_since_the_baseline` and `schema_change check` fail until the PR number is written. Every other test touched by the branch passes (450 passed, 6 skipped).
