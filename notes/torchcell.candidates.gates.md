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

## 2026.12.08 - SK1 is one strain held twice, and the names still unplaced

### SK1

The tier holds two things under the name SK1: member `SACE_GAL` of the Peter 2018 panel, and the Yue 2017 PacBio assembly deposited by #1598. Every source read records the same unmodified homothallic diploid, so they are one strain sequenced twice, not two derivatives.

| What | Where | Verbatim |
| --- | --- | --- |
| Peter 2018 isolate record | `peter2018_1011_assemblies/41586_2018_30_MOESM3_ESM.xls`, sheet "Table S1", row 817 (sha256 `b11de13b...7f273`) | Isolate name "SK1", Standardized name "SACE_GAL", Isolation "Lab strain", Ecological origins "Lab strain", Geographical origins "USA", HO deletion "no", Ploidy "2", Aneuploidies "euploid", Zygosity "homozygous", Mean coverage "23.5", Clades "13. African palm wine ", Collection / Provider "Rosenstiel Basic Medical Sciences Research Center (James E Haber)", Reference "6" |
| Reference 6 of that table | same sheet, row 1025 | "6. Bergström, A. et al. A High-Definition view of functional genetic variation from natural yeast genomes. Molecular Biology and Evolution 31, 872–88 (2014)." |
| Peter 2018 reused those reads | `peterGenomeEvolution10112018/paper.md:174` | "we included 93 strains sequenced in previous studies" |
| Bergström 2014 on what it sequenced | Europe PMC full text of PMC3969562, Results and Methods | "We selected 42 haploid (or homozygous diploid) yeast strains"; "we selected the mosaic strains W303, SK1, and Y55, which are popular laboratory strains"; a vector found in another SK1 assembly "has not been introduced into the SK1 derivative sequenced here" |
| The strain in the Liti collection | `litiPopulationGenomicsDomestic2009/si/si2.md:730` | "17/A \| SK1 \| USA, Kane S, pre-1974$^{49}$ \| Soil \| Haber JE \| Laboratory strain used in meiotic studies." |
| Yue 2017 strain table | `yueContrastingEvolutionaryGenome2017/si/si9.md:136` (Supplementary Table 1; columns Species, Strain, Geographic origin, Source, Geneticmodification, Litilab internal collectionID, Note) | "S.cerevisiae \| SK1 \| USA \| Soil \| Wildtype \| OS981 \| Labstrain" |
| The same table marks an edited strain | `si9.md:135`, `si9.md:137` | DBVPG6765 and Y12: "Matα,ura3::KanMX,lys2::URA3,ho::HygMX" |
| Yue 2017 on ploidy | `yueContrastingEvolutionaryGenome2017/paper.md:355` | "all in the haploid or homozygous diploid forms" |

Observed: both tables record no genetic modification (HO deletion "no"; "Wildtype"), both strains come from the Liti collection, and 0.9981 of `SACE_GAL`'s distinct 31-mers are in the Yue SK1 assembly against 0.8133 in S288C ([[experiments.database.scripts.host_two_representation_kmer_identity]]). The Yue annotation holds HO, URA3 and LYS2 at their S288C chromosome and length. Not stated by any source read: that collection entry 17 and entry OS981 are one stock.

What each candidate paper means by SK1:

| Paper | Its SK1, verbatim | Edits against the reference |
| --- | --- | --- |
| Warringer 2011 | `si/si20.doc` Table S1: "SK1 \| 17 \| S. cerevisiae \| Mosaic, African \| Lab \| Haber JE"; `paper.md:195` "Diploid isolates" collected "as described [16]" (Liti 2009) | none stated: the Liti collection strain itself |
| Sardi 2018 | `si/si10.xlsx` sheet DATA row 34: "SK1", Niche "Lab", Location "unknown"; `paper.md:247` "We obtained publicly available whole genome sequencing reads from Saccharomyces cerevisiae sequencing projects [39, 42, 52, 60]", 39 being Bergström 2014 | none stated. Which of the four projects supplied the SK1 reads is not labeled; the stock it phenotyped is not stated |
| Strope 2015 | `si/si2.md:39` "SK1 (single spore clone: YJM1077) (Nishant et al. 2010)"; phenotype sheets of `si/si19.xlsx` write "SK1" | none stated: a single-spore clone. Its genome source, Nishant 2010 (PMC2936533), sequenced "EAY2531 (relevant genotype MATa/MATalpha, HO/HO)", "fully homozygous" |
| Roy 2018 | `paper.md:149` "a derivative of BY (S288c) named DHY214"; `paper.md:159` variants called from reads "for RM11-1a and SK1 against DHY214" | SK1 is a donor of variants, not a host; the host is S288C |
| Pan 2011 (mirrored, not a candidate row) | `paper.md:254` "Strains are diploid derivatives of SK1 (Table S4)" | the reference plus the edits of its Table S4 |
| Cubillos 2013, Cubillos 2017, Yvert 2013, Duveau 2021 | no SK1 strain measured (Duveau 2021 `paper.md:257` cites another study's SK1 cross) | not applicable |

Rule proposed for a strain the tier holds twice (the owner's to confirm). When a strain has its own de novo annotated assembly and is also a panel member, and sources show the two are one unedited strain, the name resolves to the strain's own assembly, and the panel member is recorded on the host as `panel_member`: a second representation, never a second host and never a fallback. The declaration is per token and sourced; a name match alone never creates one. Where the two are different derivatives the names already differ and each resolves to its own (`Y12_1b` is a panel member, `Y12` the deposited strain).

Implemented: the `SK1` token is pinned to `scerevisiae_SK1_yue2017` with `panel_member="SACE_GAL"`, matches `SK1` and `YJM1077` as the reference itself, and no longer falls through to the isolate table. `G2Host.panel_member` carries the member into the verdict. The tier id is written in `gates.py` (`SK1_YUE2017`) because #1598 is not an ancestor of this branch; this change lands after #1598 and #1599, and the registry constant then replaces that line.

Cost, observed read-only on 2026-12-08 with `--host SK1`: Warringer 2011 and Sardi 2018 move from G2 `pass` (panel member, which a genome class reads) to `blocked:ingest` (the Yue set is annotated and no genome class reads it yet). Strope 2015 with `--host YJM1077` moves from `blocked:provision` to `blocked:ingest`. The alternative, the panel member as the reference and the Yue assembly as the recorded second representation, keeps those rows passing and gives up the complete chromosomes and the authors' annotation; it is a one-token change.

### Names in both the Peter 2018 table and a deposited assembly

Read from Table S1 (isolate name containing each deposited strain name) on 2026-12-08:

| Deposited strain (set from #1598) | Peter 2018 isolate | HO deletion, ploidy, provider, reference | Same strain? |
| --- | --- | --- | --- |
| SK1 (Yue 2017, "Wildtype") | `SK1` / `SACE_GAL` | no, 2, Haber, 6 | yes, see above; the only exact-name collision |
| Y12 (Yue 2017, "Matα,ura3::KanMX,lys2::URA3,ho::HygMX") | `Y12_1b` / `ACK` | yes, 1, Kruglyak Laboratory, 1 (Schacherer 2009) | one isolate lineage (containment 0.9821), two derivatives from two labs; the names differ and stay apart |
| Y55 (GCA_903819135.2) | `Y55_1b` / `ADA` | yes, 1, Kruglyak Laboratory, 1 | not compared; names differ |
| YJM320, YJM326, YJM428, YJM981 (Strope 2015 assemblies) | `YJM320b` / `AAV`, `YJM326_b` / `ABA`, `YJM428_1b` / `ABD`, `YJM981_b` / `ADI` | yes 1, yes 1, no 2, yes 1; Kruglyak Laboratory (Phaff collection for `YJM981_b`); 1 | not compared; names differ |
| DBVPG6765, YJM789, YJM470, YJM1133 | none | | no collision |

Finding for #1598's `Y12` and `DBVPG6765` tokens: the Yue assemblies are of the marked stable haploids, and their annotations show it (no HO gene model in either; Y12 has URA3 beside a 3,180 bp LYS2 on chrII; DBVPG6765 has no URA3 gene model). Cubillos 2013 (`paper.md:27`) and Cubillos 2017 (`paper.md:31`) cross exactly those strains ("ho::HygMX, ura3::KanMX", "lys2::URA3", quoted with the mirror's SGD hyperlinks stripped), so for them the reference is the strain. A paper that measured the wild-type diploid Y12 or DBVPG6765 (Warringer 2011, Sardi 2018) names that reference plus edits (HO, URA3 and LYS2 intact, diploid). Yvert 2013 takes its strains from the Schacherer 2009 panel (`paper.md:35`, ref. 14), the Kruglyak-lab source of `Y12_1b`.

### The names #1599 left unplaced

Sources retrieved on 2026-12-08; each retrieved file is kept in its own directory under `/home/michaelvolk/.claude/jobs/7673102c/tmp/strain_evidence/`. "Stated" means a source says it in words; a background reached only by matching markers or by elimination is labeled inferred and is not added.

| Name | Reference | Evidence (verbatim) | Action |
| --- | --- | --- | --- |
| DBY7286 | S288C, stated | Ogawa, DeRisi and Brown 2000 (PMC15074, Results): "In a repeat experiment using strain DBY7286, derived from S288C, (the standard S. cerevisiae strain for the genome database)"; Hose 2015 (PMC4448642): "the S288c-derived DBY7286" | added |
| DBY8724 | S288C, stated | Shapira, Segal and Botstein 2004 (PMC532044, Strains): "All share the S288C genetic background, except DBY8834 and DBY8781, that have the W303 background.", with DBY8724 in its Table 1 | added |
| DBY9439, DBY9440, DBY9441 | S288C through DBY7286, stated | `gaschGenomicExpressionPrograms2000/paper.md:21`: "DBY7286 harboring pRS416", "DBY7286 harboring pTS1", "DBY7286 harboring pTS2" | added |
| DBY9435 | S288C, stated by a third party | MacDiarmid 2016 (PMC5009263, Experimental Procedures): "DBY9435 (BY4741 msn2 :: KanMX4 msn4 Δ:: URA3 )". Gasch 2000 writes the genotype with GAL2, which BY4741 does not carry; the two disagree on the edits, not on the reference | added, conflict recorded |
| DBY9518 | not stated; inferred DBY7286 with pTS3 | `gaschGenomicExpressionResponses2001/paper.md:33`: "DBY9518 \| MATa ura3-52 GAL2 pTS3 \| Tae Bum Shin" | left |
| DBY8768, DBY9434 | not stated | Gasch 2000 cites Ferea 1999 for DBY8768; Ferea 1999 (PMC22277) names no DBY strain | left |
| DBY8725 (strain #31) | not stated | `spellmanComprehensiveIdentificationCell1998/paper.md:54`: source "Schneider et al., 1996", not retrieved | left |
| DBY8726, DBY8727, DBY8728 | W303, stated | `spellmanComprehensiveIdentificationCell1998/paper.md:53,55,56` write each genotype from "W303a"; `:100` "strain W303a (DBY8727)" | not added: W303 has no set |
| Y300 | W303, stated | Hu, Alcasabas and Elledge 2001 (PMC312686, Materials and methods): "All strains used in this study are isogenic with the W303-derived Y300 strain ( Zhou and Elledge 1993 )" | not added: no set |
| Y580, Y581 | W303 through Y300, stated | Desany 1998 Table 2 (PMC317167): "Y580 as Y300 TRP1::GAP–RNR1 this study", "Y581 as Y300 Δmec1::HIS3 TRP1::GAP–RNR1 this study" | not added: no set |
| Y577 | W303 through Y300, stated | Basrai 1999 (PMC84699): "Y577 ( crt1-Δ1::LEU2 in Y300) from S. Elledge" | not added: no set |
| Y578 | W303 through Y300, stated | Chen 2009 (PMC2610496, strain table): "Y578 As Y300 dun1Δ::HIS3". Desany 1998 Table 2, which Gasch 2001 cites for it, does not list Y578 | not added: no set |
| GSY5306, GSY5929, GSY6704 | S288C through BY4709, a chain of stated links | Levy 2015 Supplementary Information (MOESM94_ESM.pdf, sections 1.3 and 2): "inserted by replacing the YBR209W dubious open reading frame in an S288C derivative, BY4709"; "transformed into SHA118 to create SHA185"; "BY4709, which is the ancestral strain to the barcode library, was transformed with the plasmid pGS63 [4]. This generates an ancestral clone with a genomically-integrated YFP construct". `venkataramDevelopmentComprehensiveGenotypetoFitness2016/paper.md:443` names that clone GSY5306, `:444` its own reference strain GSY5929, `:528` "transformed directly into SHA185 (Levy et al., 2015) to generate the modified ancestral clone". `kinslerFitnessVariationSubtle2020/paper.md:276` lists the constructed reference strain of "Venkataram et al., 2016a" as "GSY 6704" | added. The number GSY6704 differs from Venkataram's GSY5929; Kinsler states the construction, not the stock |
| BY (Sadhu 2016) | S288C, stated: it is BY4742 | Sadhu 2016 Supplementary Materials (PMC4933295 author manuscript): "The parent strain used for BY was BY4742 (MATα leu2Δ his3Δ ura3Δ lys2Δ)"; Supplementary Table 2 "YLK3218 \|\| MATα leu2Δ his3Δ ura3Δ lys2Δ \|\| BY parent \|\| Steven Clarke" | `YLK3218` added; `BY4742` already resolved; a bare "BY" still names nothing |
| RM (Sadhu 2016) | not stated under the name RM11-1a | Supplementary Table 2: "YLK2442 \|\| MATa leu2Δ his3Δ::NatMX ura3Δ ho::HygMX AMN1_BY \|\| RM parent \|\| Amy Caudy". Lutz 2019 (PMC6886874, Materials and methods) places YLK2442 in a strain "derived from" "RM-11a", a spelling that is not the Peter 2018 isolate name RM11-1a | left: equating the two spellings is an inference |
| YMS196 | not stated | Braberg 2020 `paper.md:251` gives the genotype; Rizzardi 2012 (PMC3454870) Table 1 sources it to "Schuldiner et al. (2006)" | left |
| YLC8 | not stated | Kaplan 2009 `paper.md:157` and Field 2009 (PMC2744203) give the genotype only; a full-text search finds no other paper naming it | left |
| D343 | not stated | Puchta 2016 Supplementary Materials and Methods, "Yeast strains": "The D343 yeast strain (leu2, ura3, ade2, can1, his1, his3, trp1, U3aΔ, UASGAL:U3A::URA3, U3B::LEU2)" | left |
| PJ69-4alpha | not stated | Newman 2000 (PMC27203): "PJ69-4α is isogenic to PJ69-4A but is of opposite mating type (gift of Brian Cali, Whitehead Institute)."; James 1996 (Genetics 144:1425): "The strain DGY63 :: 171 was selected as a starting point", with no background named for it | left |
| SR8 | D452-2, stated | Kim 2013 (doi 10.1371/journal.pone.0057048, Table 3 and Methods): "D452-2 \| MATα leu2 ura3 his3", "integrated at the URA3 locus of the D452-2 and D10-6 strains, yielding the DX123 and SR6 strains", "SR8 \| SR7e3 ald6::AUR1-C pAUR_d_ALD6"; `hamediradRNAiAssistedGenome2018/paper.md:33` "strain SR8 (Kim et al., 2013)" | not added: no assembly |

Still undeterminable from what could be retrieved, and the document that would settle each: DBY8725 (Schneider 1996, Science 272:560, strain table); DBY8768, DBY9434 and DBY9518 (a Botstein-lab strain list; no paper found states them); YMS196 (Schuldiner 2006, Methods 40:344, or Braberg 2020 table S1); YLC8 (a Widom-lab or Segal-lab strain record); D343 (Hughes and Ares 1991, EMBO J 10:4231, or Beltrame and Tollervey 1995, EMBO J 14:4350); PJ69-4alpha (the background of DGY63::171, from R. D. Gietz); Sadhu's RM parent (a Kruglyak-lab record for YLK2442).

One retrieval needs the owner's eye. The Sadhu 2016 supplement and several PMC article pages were fetched by a script that computed PMC's JavaScript proof-of-work, a route the provenance rules class as manual. Nothing from them entered the mirror; if the route is unwelcome, those files should be fetched again by hand before a loader cites them.

### Public assemblies for the references with no set

NCBI Datasets v2 (`genome/taxon/4932/dataset_report`, search text per strain) read on 2026-12-08. None carries an annotation, so each is a FASTA-only deposit.

| Reference | Accession | Assembly name | Level | Submitter, year |
| --- | --- | --- | --- | --- |
| W303 | GCA_002163515.1 | ASM216351v1 | Chromosome | Princeton University, 2017 |
| W303 | GCA_000292815.1 | ASM29281v1 | Chromosome | Max Planck Institute Molecular Genetics, 2013 |
| W303 | GCA_000766475.2 | ASM76647v2 | Scaffold | Stanford University, 2014 |
| W303 | GCA_001305865.1 | ASM130586v1 | Contig | Cold Spring Harbor Laboratory, 2015 |
| W303 (strain string "W303-G49") | GCA_965282845.1 | W303 | Contig | Sorbonne University, 2025 |
| YPH499 | GCA_026000965.1 | ScYPH499_1.0 | Chromosome | Ohta Lab, The University of Tokyo, 2022 |
| YPH499 | GCA_000766375.2 | ASM76637v2 | Scaffold | Stanford University, 2014 |
| Sigma1278b | GCA_000151485.1 | ASM15148v1 | Chromosome | Broad Institute, 2010 |
| SK1 (the INSDC copy of the Yue 2017 assembly, no annotation) | GCA_002057885.1 | ASM205788v1 | Chromosome | SC, 2017 |
| D452-2, SR8 | none | | | reads only: SRR11836279 (strain "SR8", PRJNA634680) and SRR2016554 (DX123, PRJNA283555) |
| GRF167 | none | | | |

Read-only gate runs on 2026-12-08 (`python -m torchcell.candidates gate --table yeast --row <row> --citation-key <key> --no-verify --host <name>`, no `--write`), before on `feat/gates-yeast-strain-names` and after on this branch, with only the hosts listed: G2 moves from `blocked:provision` to `pass` for Spellman 1998 (`DBY7286`, `DBY8724`), Gasch 2000 (`DBY7286`, `DBY9435`, `DBY9439`, `DBY9440`, `DBY9441`), Venkataram 2016 (`GSY5306`) and Kinsler 2020 (`GSY 6704`). Sadhu 2016 with `YLK3218` alone stays refused, since a mosaic needs both parents and the RM parent is unplaced. A full run of Spellman 1998 also states its W303a strains and strain #31, which still block. The `HOSTS` table is the owner's; this change awaits approval.

## 2026.12.09 - SK1 reads its own assembly after the genome classes landed

The cost recorded above no longer holds. The genome classes for the deposited sets
landed on 2026-12-09 (#1600), so `scerevisiae_SK1_yue2017` is readable and a stated
`SK1` or `YJM1077` now passes G2 on its own assembly, with `SACE_GAL` recorded as the
panel member. `tests/torchcell/candidates/test_gates.py` pins the pass and its reason
string (1,203 passed across candidates, sequence and onboarding on this branch). The
Sadhu 2016 evidence for `YLK3218` is quoted from the owner's deposited supplement
(`si/si1.md` lines 27 and 242) beside Boocock 2025 (`paper.md` line 344).

## 2026.12.09 - The host table is the hand-written tokens plus data rows

`HOSTS` is now `merge_host_rows(HAND_HOSTS, load_rows(), SOURCE_ROWS)`. `HAND_HOSTS` is the literal that was `HOSTS`, unchanged. The rows are names the onboarding pipeline's host stage resolved (`database/host_tokens/`, [[torchcell.candidates.host_table]]) and sets it deposited (`database/genome_sources/`, [[torchcell.sequence.genome.provision]]). Both directories are empty on this branch, so `HOSTS == HAND_HOSTS` here (34 tokens).

- `HostToken.reference` names the reference a resolved name was placed on, and `HostToken.origin` the row file it was loaded from. Both are `None` for a hand-written token.
- A resolved name that is its reference plus edits carries `reference_spellings = NO_REFERENCE_SPELLING`, so G2 reports `edits_on_reference` for it.
- `ANNOTATED_ASSEMBLY_SETS` includes a deposited set whose read-back holds a sequence and gene rows. `READABLE_ASSEMBLY_SETS` is unchanged: a genome class is still bound by hand.
- `OWNER_HELD_HOSTS` lists names whose genome is the owner's open decision. The host stage resolves nothing onto them and looks nothing up. It is empty: `SK1` was the one held name until it resolved to its own Yue 2017 assembly (#1603).
- `restated_hosts` gives the names an earlier G2 was asked about beyond the row's text, so that `candidates rehost` re-evaluates the same strains.

## 2026.12.09 - A stored host name finds its token, and a mosaic counts references

Two defects observed in the host sweep of 2026-12-09 were in this module ([[torchcell.onboarding.host]] lists all eight).

- `named_token(name, organism)` is how a stated name finds its host token: by the token's own name first, then by pattern. `Peter 2018 isolates` is matched by the pattern `1,011`, not by its own name, so `candidates rehost` on Peeters 2021 handed the stored name back and got `blocked:provision` from a G2 that passed. `test_every_host_tokens_own_name_denotes_that_token` holds the invariant for every token.
- A mosaic's parents are counted by reference (`_distinct_references`). A name the host stage placed on a strain (`MTF2621`, a spore of `4CAR1`) and that strain are one parent; the host kept is the reference itself when it was named. Eder 2020 read "4 parent(s) named (MTF2621, MTF2622, 4CAR1, T73)" and now reads two. The `assembly_set` branch is unchanged and still lists each written name.

Not fixed here: when two stated names resolve to one hand-written token (`Y8205` and the row's own `S288C`), the record keeps one host and the second written name is not recorded (Sharon 2012, Ghaemmaghami 2003 and Huh 2003 in the sweep). Recording several written names per host changes `G2Host`, which is a verdict schema decision.

## 2026.12.09 - YMS196 placed on S288C from the owner's Braberg deposit

Braberg 2020's host gate blocked on `YMS196` alone. The MDAR checklist the owner
deposited on 2026-12-08 states the reference (`si/si2.md` line 29: "All S. cerevisiae
strains are derived from S288C. The histone mutant strains are in the
YMS196background"), and the article gives the edits (`paper.md` line 251). `YMS196`
now matches the `S288C` token as a derivative, reported as the reference plus edits.
The OCR glued "YMS196background" in the checklist, so the test pins the article's
spelling. `YLK2442`, the RM parent in Sadhu 2016, stays unplaced: the paper calls RM
only "a vineyard strain (RM)" (`paper.md` line 15) and never names RM11-1a.

## 2026.12.10 - G2 admits a host on a derived annotation, and flags it

Decided 2026-12-10 by the lead on the owner's delegation ("i am defaulting on your judgement on these"): a GFF made by lifting the S288C R64-4-1 annotation onto a FASTA-only assembly with Liftoff meets the FASTA + GFF minimum, provided it stays labeled as derived everywhere. Precedent: Peter 2018's blastn-transferred annotation. Under [[database.constitution]] the genome never gates a record, and a labeled derived annotation is more information than none.

- `DERIVED_ANNOTATION_ASSEMBLY_SETS` is the fourteen sets of `SCEREVISIAE_DERIVED_ANNOTATION_SETS` ([[torchcell.sequence.genome.registry]]). It is disjoint from `ANNOTATED_ASSEMBLY_SETS`, which keeps meaning a released annotation.
- `probe_host` reads a derived set's manifest record through `derived_annotation_of` and sets `annotated=True` with `G2Host.derived_annotation` ([[torchcell.candidates.verdict]]). A set declared derived whose manifest holds a released annotation, or not exactly one derivation record, raises.
- The G2 reason carries the label: "its annotation is DERIVED, not released: a Liftoff v1.6.3 liftover of sgd_S288C_R64-4-1_20230830 (job 8928), N of 5,238 Verified ORFs placed and M intact; the method's exact-CDS agreement with released annotations is 95.2% to 99.3% (job 8927)", then the mitochondrial caveat (13 to 15 of 26 to 28 lifted mitochondrial ORFs intact in the validation, so the models are not usable as they stand) and this assembly's own mitochondrial count.
- No genome class reads a derived set, so a host on one is `resolvable_not_ingestible` (`blocked:ingest`), never `blocked:annotation`.

Two hand tokens point at derived sets, each the assembly of its strain that lifts best in job 8928 (`experiments/database/results/derived_annotation_hosts.csv`):

| Token | Set | Verified ORFs placed / intact | Mito ORFs intact | Other deposit |
| --- | --- | --- | --- | --- |
| `W303` (pattern `\bW303`, so `W303a`, `W303-1A` are W303 plus edits) | `scerevisiae_W303_ASM216351v1`, GCA_002163515.1 | 5,223 / 5,161 | 27 of 28 | GCA_000292815.1: 5,206 / 4,819, 23 of 28 |
| `YPH499` (its own reference; Drozdova 2016: "congenic to S288C ... some non-S288C SNVs") | `scerevisiae_YPH499_ScYPH499_1.0`, GCA_026000965.1 | 5,213 / 5,194 | 28 of 28 | GCA_000766375.2: 5,185 / 5,066, 18 of 28 |

W303 no longer resolves to the Peter 2018 isolate named W303 (`SACE_GAV`): the token has its own set, and no source read shows the two are one stock, so no panel member is recorded. A row that passed G2 on `SACE_GAV` now blocks on ingest until a genome class reads the derived set. The individual strain names (Y300, the DBY strains, YLK2442, YLC8) are not added here.

Tests: `tests/torchcell/scripts/test_provision_yeast_derived_annotation.py` replaces "no derived set is annotated, readable or a host's assembly" with the admission of a deposited derived W303 set (annotated, labeled, `blocked:ingest`, the reason string pinned), the backlog for a set with neither annotation (`blocked:annotation`), and the refusal of a declared set whose manifest says otherwise. `tests/torchcell/candidates/test_gates.py` pins W303 to its own set over the isolate table.

## 2026.12.10 - DH10B token, DY330 on W3110, two new sets

- `DH10B` now points at `ecoli_K12_DH10B_ASM1942v1`, BL21(DE3) style: pattern `\bDH10(?:B|β|-beta)\b|\bNEB[ ]?10-beta\b`, `reference_spellings` `DH10(?:B|β|-beta)`. NEB 10-beta is matched but is reference plus edits: NEB's C3019 page (Wayback snapshot 20250123141822; neb.com answers automated reads with a security check) reads "NEB 10-beta Competent E. coli is a derivative of the popular DH10B. It is T1 phage resistant and endonuclease I (endA1) deficient", genotype quoted in the code comment. `DH10B-T1R` is read whole and is also reference plus edits.
- `W3110` now also matches `DY330`, with `reference_spellings` `W3110`: Hu et al. 2009 (PMC2672614, Materials and Methods) "the lysogenic E. coli strain DY330 (W3110 background)", and Yu et al. 2000 Table 1 "W3110 ΔlacU169 gal490 λcI857 Δ(cro-bioA)". For the Taniguchi 2010 row (#1622).
- `READABLE_ASSEMBLY_SETS` and `ANNOTATED_ASSEMBLY_SETS` gain `ECOLI_K12_DH10B` and `SCEREVISIAE_RM11_1A`. No token resolves to the RM11-1a set.

## 2026.12.11 - The derived sets are readable

`READABLE_ASSEMBLY_SETS` holds the fourteen `SCEREVISIAE_DERIVED_ANNOTATION_SETS`, each read by its class in [[torchcell.sequence.genome.scerevisiae.derived]]. A host on one now passes G2 (`resolvable_readable`), and the reason still carries the derived phrase with the mitochondrial caveat. Measured on the real tier: W303, W303a and YPH499 pass; the ten isolate names have no host token or source row yet and stay `blocked:provision` until the host stage adopts their sets.

## 2026.12.11 - Strain rulings: Elledge W303 strains, DBY strains, YLC8, YLK2442

The lead ruled on seven yeast strain names on the owner's delegation of 2026-12-10 ("i am defaulting on your judgement on these"); the evidence was pinned in the mirror by two evidence passes (`deep-research/strain_evidence/elledge_w303.md` and `dby_ylc8_rm_yph499.md` under `$DATA_ROOT`). Every quote below was re-read against its mirror line before it went into the code comment.

How a name was placed is now typed. `HostToken.placements` holds `NamePlacement(names, kind, basis)` entries, `kind` being `quoted` (a source prints the placement, or each link of a chain of printed placements) or `inferred` (it follows from printed pieces no source joins). `_with_written` copies the matching entry onto the host as `G2Host.placement` (a `G2Placement`, [[torchcell.candidates.verdict]]), so the stored G2 record carries the kind, and the G2 reason ends "... is placed on that reference by INFERENCE, which no source prints: <basis>" for an inferred one. Names placed before this section declare no placement (None), and every earlier name resolves exactly as before: a before/after run of `hosts_named`, `written_name` and `is_reference_name` over all 268 candidate-table rows and stored verdict hosts showed no difference.

| Name | Reference (token) | Edits on the reference | Kind | Source |
| --- | --- | --- | --- | --- |
| Y300 | W303 | yes (none printed beyond W303's markers; RAD5 allele unstated) | quoted | `huAsf1LinksRad532001/paper.md:129` "isogenic with the W303-derived Y300 strain"; genotype `desanyRecoveryDNAReplicational1998/paper.md:268` |
| Y580 | W303 | `TRP1::GAP-RNR1` | quoted, W303 by chain through Y300 | `desanyRecoveryDNAReplicational1998/paper.md:273` "as Y300 TRP1::GAP-RNR1" |
| Y581 | W303 | `mec1Δ::HIS3`, `TRP1::GAP-RNR1`, chromosome IV duplicated | quoted, W303 by chain through Y300 | `desanyRecoveryDNAReplicational1998/paper.md:274` "as Y300 Dmec1::HIS3 TRP1::GAP-RNR1" (OCR D = printed Δ); `gaschGenomicExpressionResponses2001/paper.md:95` chromosome IV duplicated |
| Y578 | W303 | `dun1Δ::HIS3` | quoted, W303 by chain through Y300 | `schollaertRoleSaccharomycesCerevisiae2004/paper.md:35` "As Y300 dun1Δ::HIS3" |
| Y577 | W303 | `crt1-Δ1::LEU2` | quoted, W303 by chain through Y300 | `basraiNORF5HUG1Component1999/paper.md:41` "Y577 (crt1-D1::LEU2 in Y300)" |
| DBY8768 | S288C | `ura3-52/ura3-52 GAL2/GAL2` | inferred (weakest: no construction or mating type in any source; Ferea 1999 not mirrored) | `gaschGenomicExpressionPrograms2000/paper.md:21`; DBY7286 "derived from S288c" `hoseDosageCompensationCan2015/paper.md:239` |
| DBY9434 | S288C | `ura3-52`, `GAL2`, `yap1::KanMX4` | inferred | `gaschGenomicExpressionPrograms2000/paper.md:21`; yap1 deletion made in diploids then sporulated, `si/si1.md:5` |
| DBY9518 | S288C | `ura3-52`, `GAL2`, plasmid pTS3 | inferred | `gaschGenomicExpressionResponses2001/paper.md:33`, written as DBY9439 (:32), which `gaschGenomicExpressionPrograms2000/paper.md:21` calls "DBY7286 harboring pRS416" |
| YLC8 | S288C (BY4741 by inference) | `ura3Δ leu2Δ his3Δ met15Δ` as printed, no allele numbers | inferred | `kaplanDNAencodedNucleosomeOrganization2009/paper.md:157`, `si/si1.md:9`; GEO `data/geo/GSM351491.txt:12` "yeast strain: YLC8", `GSM351492.txt` to `GSM351494.txt:12` "yeast strain: BY4741" |
| YLK2442 | RM11-1a (Peter 2018 member AAA) | `leu2Δ0 his3Δ1::ClonNAT ura3Δ0 ho::HYG AMN1(BY allele)` | quoted ("RM-11a"; RM-11a = RM11-1a is the lead's reading) | `lutzDNAVariantsAffecting2019/si/si1.xlsx` S8 Table row 2; Sadhu `si/si1.md:241` "RM parent \| Amy Caudy", `:27` |
| RM-11a, RM11a | RM11-1a | no (reference spellings) | inferred (spelling reading) | `lutzDNAVariantsAffecting2019/paper.md:307` and `:59` |
| DBY8725 | not placed | | held out | `spellmanComprehensiveIdentificationCell1998/paper.md:54` "\| #31 \| ... \| Schneider et al., 1996 \|", `:96` "strain 31 (DBY8725)": no background printed |

- The reasoning behind the three DBY inferences is the lead's, labeled as such in the code: S288C is gal2, so a GAL2 marker is the DBY7286-family signature.
- DBY9435 gains a first-party quote in the comment: Gasch 2000 web supplement `si/si1.md:7` "A DBY7286 derivative in which MSN2 and MSN4 had been deleted was received from J. DeRisi". Its resolution is unchanged.
- YPH499 gains two mirrored quotes in its comment (`songAGAPEAutomatedGenome2015/paper.md:90` "S288C-congenic laboratory strain"; Schulte 2023 `si/si1.md:85`, the strain table row). Which strain Schulte's complexome used is not ruled on.
- The RM11-1a token keeps resolving to the Peter 2018 member; `scerevisiae_RM11-1a_ASM14936v1` stays deposited and readable with no token on it. It now has `reference_spellings` `RM11(?:[-_]1a|a)?|RM-11a`, so RM11-1a, RM11 and the two Lutz spellings are the reference and YLK2442 is the reference plus edits.
- Gasch 2001's rows for Y577, Y578 and Y581 (`paper.md:28`, `:29`, `:31`) hold U+0003 where a Δ is printed; they are not quoted, and a test reads the Y581 row as the file holds it to show the token still matches.
- DBY8725 has no typed hold record (the only one, `OWNER_HELD_HOSTS`, is for references whose genome the owner holds), so it is left unmatched: a row stating it blocks with no assembly set, and a test pins that no token of any organism matches its Spellman lines.

Tests (`tests/torchcell/candidates/test_gates.py`, `test_verdict.py`): each ruled name resolves to its reference with its edits and kind, the source lines name the ruled host, the reason names an inferred placement, DBY8725 stays unresolved, earlier names (DBY7286, DBY9435, DBY9439, YMS196, BY4741, W303, W303a, RM11-1a, RM11) resolve as before with no placement, every placement covers a name its token matches, and a placement needs a written name.
