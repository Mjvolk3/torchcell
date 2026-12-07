---
id: k27sbvlkpa5gpknsae3vlwf
title: Brogaard2012
desc: ''
updated: 1796498298643
created: 1796498298643
---

## 2026.12.05 - Loader, schema leaf and count accounting

Loader: `torchcell/datasets/scerevisiae/brogaard2012.py`, class `NucleosomePositionBrogaard2012Dataset`. Tests: `tests/torchcell/datasets/scerevisiae/test_brogaard2012.py`. Citation key `brogaardMapNucleosomePositions2012`, doi 10.1038/nature11142, tracking issue #1442, schema gap #1469.

### What is stored

One record is one released map. The mapped sample is one strain in one condition with six mapping experiments combined, so the calls of a map are features of one measurement and share the genotype and the environment.

| record | map | Supplementary Table | mirror file | sha256 (first 12) | released rows | stored calls |
|---|---|---|---|---|---|---|
| 0 | unique | 2 | `si/si5.txt` | `8e2b583c32a1` | 67,543 | 67,543 |
| 1 | redundant | 3 | `si/si4.txt` | `c6ed9f60b55f` | 351,264 | 351,264 |
| total | | | | | 418,807 | 418,807 |

Released rows 418,807, stored calls 418,807 in 2 records, withheld 0. The counts are asserted against the mirror by the `data`-marked tests of the test file and written by every build to `preprocess/release_ledger.json`, whose model refuses a table whose stored calls differ from its released rows.

Each row is stored as printed: chromosome name (`chrI` to `chrXVI`), position, NCP score, NCP score/noise ratio. The files carry no header; the column meaning is sourced to the legends of Supplementary Tables 2 and 3 (`SOURCED_VALUES["table_2_columns"]`, `["table_3_columns"]`).

### Findings recorded, not reconciled

- Every row of the unique map appears in the redundant map with the same two scores (67,543 of 67,543). Both tables are stored because both are released.
- The Supplementary Methods give a second pair of counts (67,517 unique and 355,923 redundant) in the read-alignment paragraph. The main text, the nucleosome-selection paragraph and both files give 67,543 and 351,264. Stored under `SOURCED_VALUES["other_counts"]`.
- The culture sentence prints the YPD recipe as 10% yeast extract, 20% peptone and 20% dextrose, ten times the standard recipe. The medium is stored under its released name YPD with the library recipe; the sentence is its provenance and the printed percentages are not stored as component amounts.
- The stated redundant threshold is a ratio of at least 0.40; the smallest released ratio is 0.400 in the redundant table and 0.404 in the unique table.
- The release does not say whether the position column is 0-based or 1-based. It is stored as printed on the build the source names (UCSC SAC2), as a released name.
- `si/si1.docx` in the mirror is the authors' list of changes for a revision, not the Supplementary Methods. The loader does not read it. The Supplementary Methods are in the Supplementary Information PDF, read through its MinerU OCR (`si/si3.md` in the literature mirror).

### Typed gaps

- `Environment.temperature` and `Environment.aerobicity`: not stated in the paper or the Supplementary Information.
- `phenotype_reference.nucleosomes`: no map of the untagged BY4741 parent exists, because the mapping chemistry cleaves from the engineered H4S47C cysteine.

### Genotype

BY4741 with the H4S47C substitution in `HHF1` and `HHF2` replaced by a ura3 marker. The paper names both genes by symbol, so each is a `ReleasedIdentifierPerturbation` under the released symbol (kinds `sequence_allele` and `deletion`). No annotation is consulted.

### Schema change

`NucleosomePositionPhenotype`, `NucleosomeCall`, `NucleosomeMapKind` and the experiment pair, additive. Record: `database/schema_changes/2026-12-05-nucleosome-position-phenotype.json` (rebuild scope `full_kg_rebuild` because the three unions and two maps gain a member; the PR needs the `schema-breaking` label and the record needs its `pr` once the PR is open). The graph node class for the new phenotype belongs to the registration step; until it exists `test_phenotype_classes_and_node_classes_are_in_bijection` fails.

### Store size estimate

`experiments/database/scripts/brogaard2012_store_size_estimate.py` builds a slice store from the first rows of both tables and takes `du -sb` of its processed directory.

| slice calls | processed bytes | bytes per call | scaled to 418,807 calls |
|---|---|---|---|
| 12,000 | 580,058 | 48.34 | 0.0202 GB |
| 48,000 | 2,132,442 | 44.43 | 0.0186 GB |

Estimate: about 0.02 GB for the one dataset class.

## 2026.12.05 - Registration

Registered for verification, build and serving.

- Verification family: `NUCLEOSOME_POSITION_DATASETS` in `torchcell/verification/runners.py`, new with this dataset because no served family holds a list of genomic coordinates. Verifier: `torchcell/verification/nucleosome_position.py`. `expected_count` is 2 records; `expected_calls` pins 67,543 and 351,264 calls. `brogaard2012.verify_build` is what `build_dataset_lmdb --verify` calls.
- L2 `released_calls` re-reads both tables from the store's `raw/` directory with the verifier's own reader and compares every stored call with the row at its index, all four columns.
- L4 reads the paper's three statements about its maps back from the calls: the closest two unique-map neighbors are at least 107 bp apart (the Supplementary Methods caller kept a center only "at least +/-107 bp away from any previously selected nucleosomes"), no redundant-map ratio is below 0.40, and every unique-map row is printed in the redundant map with the same two scores. No rule compares a name or a position with a genome.
- Graph: the `nucleosome position phenotype` node class (`biocypher/config/torchcell_schema_config.yaml`, two `CellAdapter` methods). Its properties are exactly the phenotype's fields; `nucleosomes` is a JSON string of `[chromosome, position, ncp_score, ncp_score_noise_ratio]` rows in release order. Adapter: `NucleosomePositionBrogaard2012Adapter`, conf `nucleosome_position_brogaard2012_adapter.yaml`.
- The redundant map's experiment row is one string of tens of megabytes; the generation step sizes `--read-buffer-size` from the longest row (`torchcell/knowledge_graphs/generation_array.py`), so this is a property of the build to watch, not a change made here.
- Check run before any store exists: the verifier over records assembled in memory from the two mirrored tables passes every level (418,807 of 418,807 calls equal the release; closest unique-map pair 107 bp; smallest redundant ratio 0.4; 67,543 of 67,543 unique rows in the redundant map; 15 of 15 quote audits). The built store is verified by the build stage.

## 2026.12.05 - Dev store build and L0-L4 verification

Built under slurm job 8552 (`--retire-existing --verify`), COMPLETED. Store: `$DATA_ROOT/data/torchcell/nucleosome_position_brogaard2012`, 18.2 MB processed. Released rows: 418,807 calls (67,543 unique map, 351,264 redundant map). Stored records: 2 (one per map kind), holding all 418,807 calls; difference 0, nothing withdrawn. No genome-reference rule fires; every rule below is gate-class and passed.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 2 records validated, 0 failures |
| L1 | count | observed 2, expected 2 |
| L1 | one_record_per_map_kind | 2 records over 2 map kinds |
| L1 | call_count | 418,807 calls as released (67,543 + 351,264) |
| L1 | provenance_gaps | no gap on either phenotype (the rule counts phenotype gaps; the environment carries the two typed gaps, temperature and aerobicity) |
| L2 | value_fidelity | 837,614 values checked, 0 bad |
| L2 | released_calls | all stored calls equal released rows, in release order |
| L3 | map_is_described | genome build, experiment count, growth phase named on both maps |
| L3 | reference_map_is_gapped | typed gap on both reference maps |
| L3 | calls_ascend_within_chromosome | each chromosome once, positions ascending |
| L3 | provenance_audit | 15 values, each backed by a verbatim quote (si3.md, paper.md) |
| L4 | unique_map_neighbor_spacing | closest neighbors 107 bp (bound 107 bp) |
| L4 | redundant_map_ratio_threshold | smallest score/noise ratio 0.4 (threshold 0.4) |
| L4 | unique_map_is_in_redundant_map | 67,543 of 67,543 |

Report: `/scratch/projects/torchcell-scratch/data/torchcell/nucleosome_position_brogaard2012/preprocess/verification_report.json`

## 2026.12.05 - Independent review

- Recount from the raw mirror: `si/si5.txt` 67,543 rows and `si/si4.txt` 351,264 rows (418,807), four whitespace-separated fields on every line, no blank lines, no repeated chromosome-position pair in either file, 16 chromosomes (`chrI` to `chrXVI`). The built store holds 2 records whose 418,807 calls equal the raw rows one by one, in file order, all four columns. Withheld 0.
- No row is filtered, merged or deduplicated, and no annotation or synonym table is read by the loader or the verifier. The two histone genes are stored under the released symbols `HHF1` and `HHF2`.
- Every one of the 15 quotes reads back verbatim from the sha256-pinned OCR (`paper.md` `6015cc8db049...`, `si/si3.md` `ee95e008b1bc...`); checked by hand: the strain sentence, the redundant-set sentence and the second pair of counts (67,517 and 355,923).
- `si/si2.doc` is the authors' SI guide (no OCR in the mirror). It names the four columns of both tables, "chromosome ID, position, NCP score and NCP score/noise ratio", which agrees with the column order the loader takes from the table legends. It also calls the files "Tab delimited"; the released bytes are space-padded, which the loader's whitespace split reads either way.
- Fixed: the SI sentence quoted in the candidate-table genotype text (`build_candidate_datasets_table.py`) carried U+0394 where the mirror has U+2206 in `his3∆1` and the other three alleles; it is now verbatim. The unique-map spacing bound in the verifier spec is now sourced to the Supplementary Methods' own "+/-107 bp" sentence instead of a 147 - 40 derivation. The loader did not change, so the dev store was not rebuilt.

## 2026.12.07 - Owner ruling: shared released locus, typed build, growth phase in the environment

Owner ruling of 2026-12-07 on the coordinate call sets (schema audit findings P7 and Q7). The three call-set leaves stay separate leaves: nucleosome centers here (#1472), ChIP-exo peaks (#1455) and transcript isoforms (#1515). They share one released-locus sub-model and one genome-build carrier, and this branch defines both as the anchor; #1455 and #1515 build on them.

What changed in `torchcell/datamodels/schema.py`:

- `ReleasedLocus` (new): a coordinate as its release prints it. `chromosome` as released, `start`, `end` (`None` for a point, where the release prints one coordinate), `strand` (`None` when the release prints none). Not a `GenomicSpan`: placing a released coordinate on an assembly set stays the genome layer's act.
- `CoordinateConvention` (new enum): `zero_based_half_open`, `one_based_closed`, sourced from each release.
- `ReleasedGenomeBuild` (new): the build under its released `name` and its `coordinate_convention`, value or typed gap. The convention is stated once per record, not per locus: one released table has one convention, and a release that states none needs one gap, not one per row.
- `NucleosomeCall` now derives from `ReleasedLocus` (the position column is `start`; `end` and `strand` are `None` on every call) and adds `ncp_score` and `ncp_score_noise_ratio`.
- `NucleosomePositionPhenotype.genome_build` is a `ReleasedGenomeBuild` instead of a string, and `growth_phase` is removed from the phenotype.

What changed in the loader:

- The build is `ReleasedGenomeBuild(name="UCSC SAC2")` with a `ProvenanceGap` on `coordinate_convention` (`not_reported_by_primary`). The paper, the Supplementary Methods and the table legends were searched for `coordinate`, `0-based`, `1-based`, `zero-based`, `one-based` and the aligner's convention; none states how the position column counts, and the released tables carry no header. The smallest printed position is 55, so the values do not decide it either.
- Mid-log harvest is stated in `Environment.growth_phase = exponential` (quote: "Cells grown to mid-log phase were collected, permeabilized and labelled with N-(1,10 phenanthroline-5-yl)iodoacetamide.", `paper.md`, Methods Summary).
- Counts are unchanged: 418,807 released rows, 418,807 stored calls in 2 records, 0 withheld.

Downstream of the schema: the graph node's `genome_build` property is the JSON of the carrier, its `growth_phase` property is gone, and the `nucleosomes` rows read `[chromosome, start, ncp_score, ncp_score_noise_ratio]`. L3 `map_is_described` now reads the build name from the carrier and the growth phase from the environment. The schema-change record `database/schema_changes/2026-12-05-nucleosome-position-phenotype.json` was refreshed and lists the three new symbols and the module helper `_check_released_loci`.

The dev store built on 2026-12-05 holds the earlier record shape, so it is stale and the L0-L4 table above describes that earlier build; the store is rebuilt before registration is trusted again.

Store size, measured again with the new shape by `experiments/database/scripts/brogaard2012_store_size_estimate.py`:

| slice calls | processed bytes | bytes per call | scaled to 418,807 calls |
|---|---|---|---|
| 48,000 | 2,423,258 | 50.48 | 0.0211 GB |

## 2026.12.07 - Dev store rebuild and L0-L4 verification (new record shape)

Rebuilt under slurm job 8685 (`--retire-existing --verify`), COMPLETED in 18 s. Store: `$DATA_ROOT/data/torchcell/nucleosome_position_brogaard2012`, 20.7 MB processed (0.0207 GB). Released rows: 418,807 calls (67,543 unique map, 351,264 redundant map). Stored records: 2 (one per map kind), holding 418,807 calls; difference 0, nothing withdrawn. This table replaces the 2026.12.05 one. Every rule is gate-class and passed; no genome-reference finding fires.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 2 records validated |
| L1 | count | observed 2, expected 2 |
| L1 | one_record_per_map_kind | 2 records over 2 map kinds |
| L1 | call_count | 418,807 calls as released |
| L1 | provenance_gaps | no phenotype gaps |
| L2 | value_fidelity | 837,614 values checked |
| L2 | released_calls | all stored calls equal released rows, in release order |
| L3 | map_is_described | build, experiment count, growth phase named on both maps |
| L3 | reference_map_is_gapped | typed gap on both reference maps |
| L3 | calls_ascend_within_chromosome | each chromosome once, positions ascending |
| L3 | provenance_audit | 15 quoted values read back |
| L4 | unique_map_neighbor_spacing | closest neighbors 107 bp (bound 107 bp) |
| L4 | redundant_map_ratio_threshold | smallest ratio 0.4 (threshold 0.4) |
| L4 | unique_map_is_in_redundant_map | 67,543 of 67,543 |

Report: `/scratch/projects/torchcell-scratch/data/torchcell/nucleosome_position_brogaard2012/preprocess/verification_report.json`

## 2026.12.07 - Review: the Nature version-of-record tables are a second release

An independent review found that Supplementary Tables 2 and 3 were deposited twice, with different rows, and that the loader stored only one deposit.

| deposit | file in the raw mirror | original file | map | rows | smallest ratio |
|---|---|---|---|---|---|
| PMC author manuscript (NIHMS370046) | `si/si5.txt` | `NIHMS370046-supplement-5.txt` | unique | 67,543 | 0.404 |
| PMC author manuscript (NIHMS370046) | `si/si4.txt` | `NIHMS370046-supplement-4.txt` | redundant | 351,264 | 0.400 |
| Nature version of record (Springer ESM) | `si/si7.txt` | `41586_2012_BFnature11142_MOESM263_ESM.txt` | unique | 67,548 | 0.41 |
| Nature version of record (Springer ESM) | `si/si8.txt` | `41586_2012_BFnature11142_MOESM264_ESM.txt` | redundant | 344,720 | 0.41 |

Measured on the bytes: 64,041 unique-map rows and 326,454 redundant-map rows are printed alike, all four columns, in both deposits. The author manuscript's tables print 3,502 unique and 24,810 redundant rows the version of record does not (3,319 and 15,980 of them on chrX); the version of record prints 3,507 unique and 18,266 redundant rows the author manuscript does not, every one on chrX. Within each deposit every unique-map row is in the redundant map with the same scores (67,543 of 67,543; 67,548 of 67,548), and the closest unique-map neighbors are 107 bp apart in both.

Both Supplementary Information PDFs print the same counts and threshold: "In total 351,264 positions were selected" with ratio ">=0.40" (version of record, `si/si6.md`, sha256 `51526c2d5d424e96081e7b4ff24053b7ec67473b39db352f55207a29dc60508d`). The author manuscript's tables match that text; the version of record's do not (344,720 rows, smallest ratio 0.41). The author manuscript's Supplementary Methods also print "67,517" and "355,923" in its 'Data' paragraph, where the version of record's prints 67,543 and 351,264. No correction notice was found. The disagreement is recorded, not reconciled.

Fix (commit `102dafa8b`): both deposits are author releases, so both are stored, one record per deposited file.

- The two version-of-record tables were added to the raw mirror from the literature mirror's `springer_esm` capture (retrieved 2026-12-07T20:29:19Z), with their retrieval records copied into the raw manifest.
- `NucleosomePositionPhenotype.call_ref` (new, optional by construction, an `ArtifactRef`) names the sha256-pinned table a map's calls are read from; `map_kind` alone could not tell the two unique maps apart. The schema-change record was refreshed.
- The verifier keys every rule by released table (`call_ref.path`); `one_record_per_map_kind` became `one_record_per_released_table`, and `unique_map_is_in_redundant_map` pairs each unique table with the redundant table of its deposit.

Other checks, which found nothing to fix: every one of the 16 quotes reads back verbatim from its sha256-pinned OCR file; no row is filtered, collapsed or deduplicated; no annotation is consulted; the tests pin exact counts and named rows.

Store size: estimated 0.0417 GB before the build (`experiments/database/scripts/brogaard2012_store_size_estimate.py`, 48,000-call slice, 50.23 bytes per call, scaled to 831,075 calls); measured 41,060,826 bytes processed.

## 2026.12.07 - Dev store rebuild and L0-L4 verification (four released tables)

Rebuilt under slurm job 8691 (`--retire-existing --verify`) from commit `102dafa8b`, COMPLETED in 26 s. Released rows: 831,075 (67,543 + 351,264 author manuscript, 67,548 + 344,720 version of record). Stored records: 4, holding 831,075 calls; difference 0, nothing withdrawn. This table replaces the earlier ones. Every rule is gate-class and passed; no genome-reference finding fires.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 4 records validated |
| L1 | count | observed 4, expected 4 |
| L1 | one_record_per_released_table | 4 records over 4 released tables |
| L1 | call_count | 831,075 calls as released |
| L1 | provenance_gaps | no phenotype gaps |
| L2 | value_fidelity | 1,662,150 values checked |
| L2 | released_calls | all 831,075 stored calls equal released rows, in release order |
| L3 | map_is_described | build, experiment count, growth phase named on all 4 maps |
| L3 | reference_map_is_gapped | typed gap on all 4 reference maps |
| L3 | calls_ascend_within_chromosome | each chromosome once, positions ascending |
| L3 | provenance_audit | 16 quoted values read back |
| L4 | unique_map_neighbor_spacing | closest neighbors 107 bp (bound 107 bp) |
| L4 | redundant_map_ratio_threshold | smallest ratio 0.4 (threshold 0.4) |
| L4 | unique_map_is_in_redundant_map | 67,543 of 67,543 (si5 in si4); 67,548 of 67,548 (si7 in si8) |

Report: `/scratch/projects/torchcell-scratch/data/torchcell/nucleosome_position_brogaard2012/preprocess/verification_report.json`
