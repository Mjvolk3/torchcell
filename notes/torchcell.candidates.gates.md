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

## 2026.12.08 - Yeast strain names placed on S288C by a quoted source

The `S288C` token now also matches `ATCC 201388`, `FY4`, `FY5`, `Y8205`, and a bare `FY` as a whole stated name (`^FY$`, so "FY" inside a row's prose never fires). `reference_spellings` is `S288C|BY47\d\d|BY4716|ATCC[ ]?201388`: those names stay the reference itself, as before, and FY4, FY5, FY and Y8205 are reported as S288C plus the edits the loader states. Each name was added only where a retrieved source states its reference; the quotes sit in the comment above the token.

| Name | Reference | Source read on 2026-12-08 | Action |
| --- | --- | --- | --- |
| ATCC 201388 | S288C (it is BY4741) | ATCC catalog page `atcc.org/products/201388`: "BY4741 [ATCC 4040002]", "Derived from S288C, ATCC 204508" | added |
| FY, FY4, FY5 | S288C | Jackson 2023 paper.md:215 cites Winston 1995 for FY4 and FY5; Winston 1995 abstract (PMID 7762301): "A set of GAL2+ yeast strains that are isogenic to strain S288C have been constructed."; Boer 2010 paper.md:43 | added |
| Y8205 | S288C | Kong 2021 (doi 10.1016/j.molcel.2021.04.018) key resources table: "strain Y8205: S288c MATalpha his3Δ1 leu2Δ0 met15Δ0 ura3Δ0 can1Δ::STE2pr-spHIS5 lyp1Δ::STE3pr-LEU2 Tong and Boone, 2007". A third party's statement; Tong and Boone 2007 was not retrieved | added |
| Y300 (and Y577, Y578, Y580, Y581) | W303 | Bachant 2005 (doi 10.1083/jcb.200412076): "All strains ( Table I ) are congenic with W303-derived Y300." The derivatives are placed only by Gasch 2001's genotype column (paper.md:27 to 31), which repeats Y300's markers | not added: W303 has no assembly set. NCBI holds GCA_002163515.1 (ASM216351v1, chromosome level) and GCA_000292815.1 (ASM29281v1), both without annotation |
| YPH499 | its own assembly; "congenic to S288C" is not S288C | Drozdova 2016 (doi 10.1371/journal.pone.0154722): "YPH499 originates from a strain congenic to S288C [ 77 ] but is known to have some non-S288C SNVs [ 78 ]." | not added: no set. NCBI holds GCA_026000965.1 (ScYPH499_1.0, chromosome level) and GCA_000766375.2, both without annotation |
| SR8 | D452-2 | Kim 2013 (doi 10.1371/journal.pone.0057048): "SR7e3 ald6Δ (i.e. SR8", with SR6 and SR7 described as "D452-2 expressing" XYL1, XYL2 and XYL3 | not added: no set, and an NCBI Assembly search for D452-2 returned no assembly of that strain |
| DBY7286 and the nine other DBY strains | not determined | Spellman 1998 paper.md:164 names two backgrounds, "S288C and W303", and labels only the W303 strains; that DBY7286 is the S288C one is an inference by elimination, and strain #31 (DBY8725, Schneider 1996) has no stated background. Ferea 1999 could not be retrieved (PMC and PNAS refuse scripted reads) | left |
| GSY5306, GSY6704 | not determined | Levy 2015 main text (mirror OCR) names no strain; Venkataram 2016 maps to S288C R64-1-1 without stating the background; no open-access full text in PMC names GSY5306 | left |
| YMS196 | not determined | Dai 2008 main text (PMC2701395) states its library is in "two distinct strain backgrounds, GRF167 and S288C" but does not name YMS196; its supplement was not retrieved | left |
| YLC8 | not determined | no source naming it besides Kaplan 2009 was found | left |
| D343 | not determined | Samarsky and Fournier 1998 (PMC108924), the cited source, describes test strain JH84 and does not name D343 | left |
| PJ69-4alpha | not determined | James 1996 Table 1 gives the PJ69-4A genotype with source "This study" and names no background; NCBI holds no PJ69-4 assembly | left |
| BY, RM (Sadhu 2016) | not determined | Sadhu 2016 paper.md:15 gives no strain names for the diploid's parents and its supplement was not retrieved | left |

Read-only gate runs (`python -m torchcell.candidates gate --table yeast --row <row> --citation-key <key> --no-verify --host <name>`, no `--write`), before on `feat/genome-ecoli-bl21de3` and after on this branch: G2 moves from `blocked:provision` to `pass` for Huh 2003 and Ghaemmaghami 2003 (`ATCC 201388`), Hackett 2016 (`FY`), Jackson 2023 (`FY4`, `FY5`) and Sharon 2012 (`Y8205`). The `HOSTS` table is the owner's; this change awaits approval.

## 2026.12.08 - Twelve deposited sets join the readable sets

`READABLE_ASSEMBLY_SETS` gains `ECOLI_B_BL21_DE3`, the eight NCBI yeast sets and the three Yue 2017 sets, each named with the genome class that reads it ([[torchcell.sequence.genome.ecoli.bl21de3]], [[torchcell.sequence.genome.scerevisiae.ncbi]], [[torchcell.sequence.genome.scerevisiae.gff3_fasta]]). `HOSTS` is unchanged. BL21(DE3) is listed by its registry id because it is not a member of the schema's `BacterialAssemblySet`; `schema.py` is untouched.

Observed on the real tier on 2026-12-08 with `probe_named(..., verify=True)`:

| host | assembly set | resolvable | annotated | readable |
|---|---|---|---|---|
| BL21(DE3) | `ecoli_B_BL21-DE3_ASM2266v1` | True | True | True |
| YJM789 | `scerevisiae_YJM789_ASM18143v1` | True | True | True |
| YJM320 | `scerevisiae_YJM320_Sc_YJM320_v1` | True | True | True |
| YJM326 | `scerevisiae_YJM326_Sc_YJM326_v1` | True | True | True |
| YJM428 | `scerevisiae_YJM428_Sc_YJM428_v1` | True | True | True |
| YJM470 | `scerevisiae_YJM470_Sc_YJM470_v1` | True | True | True |
| YJM981 | `scerevisiae_YJM981_Sc_YJM981_v1` | True | True | True |
| YJM1133 | `scerevisiae_YJM1133_Sc_YJM1133_v1` | True | True | True |
| Y55 | `scerevisiae_Y55_Y55_Assembly_v2` | True | True | True |
| DBVPG6765 | `scerevisiae_DBVPG6765_yue2017` | True | True | True |
| Y12 | `scerevisiae_Y12_yue2017` | True | True | True |
| SK1 | `peter2018_1011_assemblies` | True | True | True |

All twelve are `resolvable_readable`. `SK1` still resolves to the Peter 2018 isolate `SACE_GAL`, not to the Yue 2017 SK1 set, which is readable with no token pointing at it.

This is the host gate only. A row passing G2 still needs its loader, and a loader that writes records against one of these sets owes the `AssemblySet` member and its schema-change record.
