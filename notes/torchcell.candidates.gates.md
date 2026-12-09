---
id: gykx0hsb1axij3lk48l24j0
title: Gates
desc: ''
updated: 1791617770060
created: 1791617770060
---

## 2026.10.10 - Deterministic gate evaluators

Every evaluator reads bytes already held (row fields, dataset module source, the genomes tier, the mirror manifests, a dev LMDB read-only, the committed compound table). Nothing fetches and nothing builds.

| gate | function | decides from | outcomes |
|---|---|---|---|
| G1 | `evaluate_g1(row, finding)` | a recorded `SourceKindFinding`, else `status`, `klass`, `accession_confirmed` | finding decides; a row marked aggregation without a finding, or with an unconfirmed accession, is `unmeasured` (the agentic borderline case); otherwise `primary` passes |
| G2 | `evaluate_g2(row, data_root, source_kind=...)` | host tokens (`HOSTS`) in the row text, then `registry.resolve` on every manifest member | `resolvable_readable` pass; `resolvable_not_ingestible` blocked:ingest (W3110); `absent_provisionable` blocked:provision; `absent_unnamed` fail; an aggregation naming no host is `unmeasured` |
| G3 | `inventory(key, data_root)` + `evaluate_g3` | `si/` and `data/` entries of the library and raw manifests, kept apart (#495) | pass when intact; fail on sha256 drift or a bad zip; blocked:wall for a missing `manual_browser` file; blocked:deposit for a missing scripted file; `unmeasured` with no manifest |
| G4-key | `evaluate_g4_key` | DOI, accessions (`ACCESSION`, from `check_candidate_overlap.py`) and PMID against every module under `torchcell/datasets` (parsed with `ast`, never imported) and the SynLethDB source PMIDs | fail when another module's primary DOI or a shared accession or an aggregator PMID matches; a mention in another module is recorded, not failed |
| G4-value | `read_store_values` + `match_by_value` | a long released table against a dev store's records on matched samples | `G4ValueRecord.subsumed` when every released column has a sample within tolerance; best and runner-up kept, so the nearest-wrong margin is recorded |
| G5 | `evaluate_g5` | `Phenotype` subclasses of `schema.py`; `resolve_compound_identity` offline (#726) | pass; `gap` with an issue; blocked:unfiled_gap without one |

`compose_verdict` applies the stop rule: after the first fail or blocked, later gates become `unmeasured` and drop their records.

Readable assembly sets (`READABLE_ASSEMBLY_SETS`) are the schema's `BacterialAssemblySet` vocabulary plus `SGD_S288C_R64` and `PETER2018_1011`; W3110 is resolvable and outside it, which is exactly the "in no schema vocabulary yet" state `registry.py` records.

Choices the plan did not fix, made here:

- **Host extraction is a token scan.** `HOSTS` lists the strain names rows use. A row naming only the K-12 lineage resolves to MG1655 and BW25113 (the table's own note: the exact background is a loader-time provenance item). A named public strain with no deposited set (BL21, Nissle, CEN.PK, W303) is `absent_provisionable`, so it blocks rather than refuses; `absent_unnamed` is reserved for rows naming no host.
- **An aggregation with no host is G2 `unmeasured`,** because its hosts are per source record. Refusing CeCaFDB at G2 would contradict decision 15.
- **G4 passes when G4-key is clean and no dev store was compared,** with the reason saying so. A value comparison is required only where a compendium could hide the row (the Thompson case), and it then fails the gate when subsumed.
- **A dirty dev store is refused** (`DirtyStoreError`), per gotcha 6, before any record is read; the dataset class is never instantiated, so no `process()` or download can run.
- `zlib.error` and a missing end-of-central-directory record both read as a bad archive; the first is raised by `testzip()` before the CRC check on a corrupt deflate stream (found by the bad-zip test).

## 2026.10.10 - The DOI lookup skips the mirror's service stores

`citation_key_for_doi` validated every `*/manifest.json` under `torchcell-library/` and `torchcell-raw/` as a paper `Manifest`, so `gate --row` crashed before G1 on any row whose DOI no module files: `torchcell-library/_bib/manifest.json` is the bibliography store's manifest (`version`, `bibs`) and has no `citation_key`. Found on the Potel 2018 row. The lookup now skips an underscore-prefixed directory, the rule `capture_si.py`, `backfill.py` and the tc-lit server already apply to `_bib` and `_sync_reports`; `test_citation_key_for_doi` writes a `_bib/manifest.json` and fails on the old code.

A second crash on the same scan is a data defect, not this function's: `torchcell-raw/zhangCombiningMechanisticMachine2020/manifest.json` is the only one of 743 mirror manifests that fails `Manifest` (its hand-written retrieval records lack `retriever` and `sha256`), and a DOI that no manifest files reaches it in sorted order. Skipping an invalid manifest would be a silent fallback, so the record is left to the owner (#923); until then, a first gate run on an unmirrored row passes `--citation-key`.

## 2026.10.11 - The DOI lookup skips a failing manifest with a warning (#923)

`citation_key_for_doi` now reads each mirror through `scan_mirror`. A manifest that fails validation is skipped and logged as `<tree>/<key>: manifest fails validation (<n> errors), not searched for <doi>`, so another key's broken record no longer stops a row's lookup. It is not papered over: `python -m torchcell.literature.manifest validate` and the `--data` mirror test still fail on it. `inventory` and `zotero_item` read ONE key's manifest and still raise on it, which is the honest outcome for the key being asked about. The Zhang 2020 manifest that triggered this was regenerated ([[scripts.lit_migrate_legacy_raw_manifest]]), so `--citation-key` is no longer needed for an unmirrored row.

## 2026.10.11 - Folding a measured decomposition into G1

`DecompositionRecord` (citation key + sources) is what the experiment-036 audit writes under its results file's `decompositions` key; `read_decompositions` validates only that key and refuses a key decomposed twice. `decompose` returns the aggregation record with the sources and the counts they imply: studies and mirrored from the decomposition, `net_new_vs_served` under its documented rule (a study whose DOI is no dataset module's own DOI, a DOI-less study included). `with_decomposition` applies it to a `G1Run` and refuses a G1 that did not settle on an aggregation. Nothing in this module measures a decomposition.

## 2026.10.12 - G2 checks the background, not the records

G2 asks one question of a candidate: does the strain BACKGROUND it names resolve to a genomes-tier assembly (`assembly_set`), or, for a segregant panel, to a declared probabilistic representation over its parents (`haplotype_mosaic`)? It is run once per candidate row and is not a per-record gate. Owner, 2026-10-12: "the genome is separate.. it doesn't gate anything... we do that at modeling time if it is an issue." Once a dataset is admitted, no record is dropped, refused or failed because a released gene name or position disagrees with that assembly; that comparison is a `report`-class verification finding ([[torchcell.verification.report]]). Only the docstrings of `gates.py` changed.

## 2026.12.07 - BL21(DE3) host token

`HOSTS` gains a `BL21(DE3)` token (pattern `\bBL21\s*(?:\(DE3\)|-DE3\b)`, so "BL21(DE3)",
"BL21 (DE3)" and "BL21-DE3") pinned to `ecoli_B_BL21-DE3_ASM2266v1`, and the `BL21` token
no longer matches a name it covers (negative lookahead). Any other BL21 name stays on `BL21`
with no set ("BL21-trxB(DE3)", "BL21 Star (DE3)") or matches no token ("BL21star(DE3)"):
a derivative is not mapped onto the BL21(DE3) assembly without the owner's strain ruling.
The set joins `ANNOTATED_ASSEMBLY_SETS` (FASTA and GFF on disk) but not
`READABLE_ASSEMBLY_SETS` (no genome class), so a BL21(DE3) host is `resolvable_not_ingestible`.
Run read-only on 2026-12-07: Fang 2021 with `--host "BL21(DE3)"` moves from
`blocked:provision` to `blocked:ingest`; Jones 2015 with `--host "BL21star(DE3)"` stays
`blocked:provision`. The `HOSTS` table is the owner's; this change awaits approval.

## 2026.12.08 - Ten yeast host tokens pinned to deposited sets

`HOSTS` gains `DBVPG6765`, `Y12`, `YJM789`, `YJM320`, `YJM326`, `YJM428`, `YJM470`, `YJM981`, `YJM1133` and `Y55`, each pinned to its own assembly set ([[scripts.provision_yeast_genomes]]). The eleven deposited sets join `ANNOTATED_ASSEMBLY_SETS` (FASTA and GFF read back from the tier) and none joins `READABLE_ASSEMBLY_SETS`, since no genome class reads them.

Observed on the real tier on 2026-12-08 with `probe_named(..., verify=True)`: each of the ten names resolves to its set, `annotated=True`, `readable=False`, which is `resolvable_not_ingestible` (`blocked:ingest`). Before the deposit the same names had no assembly set (`blocked:provision`).

Each pattern is the strain name between word boundaries, so the Peter 2018 isolate names that extend a strain name (`Y12_1b`, `YJM320b`, `YJM326_b`, `YJM428_1b`, `YJM981_b`, `Y55_1b`, read from Table S1) stay off the tokens and resolve to their own panel members.

`SK1` is unchanged: the token keeps no set, and a stated `SK1` still resolves to the Peter 2018 isolate `SACE_GAL`. The Yue 2017 SK1 set is in the tier and in `ANNOTATED_ASSEMBLY_SETS`, with no token pointing at it, until the owner rules which material a row's "SK1" means. The `HOSTS` table is the owner's; this change awaits approval.
