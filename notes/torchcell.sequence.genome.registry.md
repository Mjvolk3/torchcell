---
id: yplo77fypz7lvl7qvl5to7l
title: Registry
desc: ''
updated: 1789364446771
created: 1789364446771
---

## 2026.09.14 - The genomes tier and its registry

`$DATA_ROOT/torchcell-genomes/<assembly_set>/` is the one on-disk home for sequence-level
reference data that the graph only points at. Each assembly set is a flat directory with a
pydantic `GenomeManifest` (`manifest.json`) that names the organism, the source release,
and every file with its sha256 and, where the bytes were reproduced from the source URL,
its `RetrievalRecord`. The per-file record is the literature mirror's `ArtifactRecord`; the
top level is a sibling of the literature `Manifest` because a genome belongs to an
organism and a release, not to a paper. Plan: [[plan.genomes-tier.2026.09.14]].

The module is the sole path authority for the loaders in scope: `resolve(assembly_set,
filename)` returns an absolute path after checking the manifest lists the file and, by
default, that its sha256 matches; `verify_assembly_set` walks a whole set for the backup
and bit-rot check; `deposit_assembly_set` writes a manifest only for files already in place
whose bytes match the records, and refuses an existing manifest. There is no fallback to
`data/sgd/genome` or the literature mirror: a machine without the tier fails at `resolve`
with the rsync that seeds it. `SENTINEL_ASSEMBLY_SETS` maps the Bloom 2019 BY parent's
stored sentinel string to `sgd_S288C_R64-4-1_20230830` so stored records never change.

Assembly sets deposited 2026-09-14 (`scripts/migrate_genomes_tier.py`,
[[scripts.migrate_genomes_tier]]):

| set | files | provenance |
|---|---|---|
| `sgd_S288C_R64-4-1_20230830` | the SGD tgz (21,142,292 B, sha256 `987e7e32...48de1`) plus its eight extracted members | container re-fetched from the SGD archive 2026-09-14; every member equals the file `data/sgd/genome/` had held, so the retrieval record is genuine |
| `peter2018_1011_assemblies` | `1011Assemblies.tar.gz` (3,999,623,201 B, sha256 `53540d09...a9b4da`), the pangenome ORF FASTA, the reference-genes tarball, the presence and copy-number matrices, and the derived member index | all five re-fetched from `1002genomes.u-strasbg.fr` 2026-09-14 and equal to the library key's copies; the index is recorded as derived from the tarball |

Measured on GilaHyper: `SCerevisiaeGenome(overwrite=False)` constructs in 0.3 s through
the registry against 0.1 s on the legacy paths (`scratchpad/genomes-tier/smoke.py`), the
difference being the sha256 of the four resolved files on every construction; gene set
6,607 and the ORF plus RNA gene universe 7,146 are unchanged.

Open items carried in the plan note: the `ReferenceGenome` assembly pointer waits for the
full-rebuild window; the `overwrite=True` default and a DDP-safe build-when-absent; an NCBI
assembly set for `s288c_ncbi.py` and `s288c_gb.py`; tier sync to Delta, IGB and the Mac;
deprecation of the legacy S288C copy once nothing reads it.

## 2026.10.07 - Bacterial assembly sets deposited

Four ids added beside `SGD_S288C_R64` and `PETER2018_1011`, each the name of a tier
directory deposited the same day by `scripts/provision_bacterial_genomes.py`
([[scripts.provision_bacterial_genomes]]); plan [[plan.bacteria-ontology-genome]] section 1
and decisions D4, D5, D8, D9.

| constant | assembly set | members | what it holds |
|---|---|---|---|
| `ECOLI_K12_MG1655` | `ecoli_K12_MG1655_ASM584v2` | 9 | GCA_000005845.2 (GBFF, FASTA, GFF3, proteins, feature table, assembly report) + GCF GBFF and GFF3 + GO Consortium `ECOLI-uniprot.gaf.gz` |
| `ECOLI_K12_BW25113` | `ecoli_K12_BW25113_ASM75055v1` | 9 | GCA_000750555.1 (same six) + GCF GBFF, GFF3 and NCBI `_gene_ontology.gaf.gz` |
| `PPUTIDA_KT2440` | `pputida_KT2440_ASM756v2` | 10 | GCA_000007565.2 (same six) + GCF GBFF, GFF3 and NCBI GAF + EBI GOA `109.P_putida_KT2440.goa` |
| `GO_RELEASE_20260805` | `go_release_2026-08-05` | 1 | `go-basic.obo` (`data-version: releases/2026-07-26`) |

One set per strain, never per host (D5): a `BW25113_` number is not an MG1655 b-number.
The sequence is deposited once per strain, from GCA, because the GCF FASTA is the same
sequence under a different header. The three strain sets pin the GO ontology by the
`go_release_2026-08-05` id rather than carrying a copy each, and BW25113 references
MG1655's GAF by the `ecoli_K12_MG1655_ASM584v2` id rather than copying it (D9). Both
references are recorded as text in the manifests' `notes`; `GenomeManifest` has no
structured cross-set field.

New role constant `ROLE_ONTOLOGY = "ontology"` for `go-basic.obo`, which is an ontology
release and not a gene annotation. `ROLE_INDEX`'s comment now also covers the NCBI feature
table and assembly report, which the plan assigns that role.

Measured on GilaHyper: all 29 members re-fetched and equal to the plan's Verified digests
(no upstream drift), all 26 NCBI members equal to NCBI's published md5, and
`verify_assembly_set` returns 9 / 9 / 10 / 1 digests. Tests:
`tests/torchcell/sequence/genome/test_registry.py` pins the four ids and, on a tmp tier per
id, `resolve` and `verify_assembly_set`, a `GenomeIntegrityError` naming both digests on a
corrupted copy, and the exact rsync hint for an absent set (27 passed).

## 2026.10.09 - `ECOLI_K12_W3110` added, deposited but not yet readable

`ECOLI_K12_W3110 = "ecoli_K12_W3110_ASM1024v1"` joins the five bacterial ids, for row 41
of the bacterial schedule (Teteneva 2024, host W3110). GCA_000010245.1 /
GCF_000010245.2, replicon AP009048.1 / NC_007779.1, 4,646,332 bp, ten members deposited
and `verify_assembly_set` returning all ten.

The constant's docstring carries the one thing a caller must know before resolving the
set: its GenBank member has 4,444 gene features and no `locus_tag` at all, so the
GenBank-first ingest refuses it and no genome class reads this set yet. The id is in NO
schema vocabulary (`BacterialAssemblySet`, `BACTERIAL_ASSEMBLY_SETS` and
`ASSEMBLY_SET_ACCESSIONS` are unchanged), so `schema_impact_check` reports no contract
change and nothing served is staled. Measurements and the open route decision:
[[torchcell.datasets.ecoli.teteneva2024]].

`tests/torchcell/sequence/genome/test_registry.py` now pins the fifth bacterial id and
runs the tmp-tier `resolve` / `verify_assembly_set` / corruption / absent-set parametrization
over it as well (30 passed).

## 2026.10.19 - `PKUDRIAVZEVII_SD108` added and deposited

`PKUDRIAVZEVII_SD108 = "pkudriavzevii_SD108_v1"`: the group's curated *Pichia
kudriavzevii* (*Issatchenkia orientalis*) SD108 genome v1, from the private repository
`Aurosish/I.orientalis_SD108_Genome_Reconstruction` at commit `8ca6a106`. 15 members
deposited flat by `scripts/provision_pkudriavzevii_genome.py` with `git_repository`
retrieval records (new `RetrievalMethod` member and retriever), `provenance_complete=True`,
`verify_assembly_set` returning all 15 ([[scripts.provision_pkudriavzevii_genome]] holds
the sha256 table). Read by `PKudriavzeviiSD108Genome`
([[torchcell.sequence.genome.pkudriavzevii.sd108]]).

The id is in NO schema vocabulary (no NCBI accession, no `GeneIdNamespace` member), so
`test_schema.py`'s registry-equals-vocabulary check names it as a deposited set no record
can pin yet; admitting it is the first SD108 loader's schema change.

## 2026.12.07 - `ECOLI_B_BL21_DE3` added, deposited but not yet readable

`ECOLI_B_BL21_DE3 = "ecoli_B_BL21-DE3_ASM2266v1"`: E. coli B BL21(DE3), GCA_000022665.2 /
GCF_000022665.1, replicon CP001509.3 / NC_012971.2, 4,558,953 bp, the KRIBB assembly whose
GenBank record cites Jeong et al. 2009 (PMID 19786035). Nine members deposited by
`scripts/provision_bacterial_genomes.py`, `verify_assembly_set` returning all nine; the
sha256 table and the reasons for this assembly over the three other complete BL21(DE3)
assemblies are in [[scripts.provision_bacterial_genomes]].

No genome class reads it and the id is in no schema vocabulary (`schema.py` untouched), so
`test_schema.py`'s registry-equals-vocabulary check excludes it with its reason, as it does
`PKUDRIAVZEVII_SD108`. `test_registry.py` pins the id and runs the tmp-tier cases over it.

## 2026.12.08 - Eleven annotated yeast host sets added, deposited but not yet readable

Eleven ids for yeast hosts whose public assembly is released with an annotation, deposited by `scripts/provision_yeast_genomes.py` ([[scripts.provision_yeast_genomes]] holds the sources, the sha256 table and the read-back counts):

- NCBI GenBank, five members each: `SCEREVISIAE_YJM789` (`scerevisiae_YJM789_ASM18143v1`, GCA_000181435.1, scaffold level), `SCEREVISIAE_YJM320`, `SCEREVISIAE_YJM326`, `SCEREVISIAE_YJM428`, `SCEREVISIAE_YJM470`, `SCEREVISIAE_YJM981`, `SCEREVISIAE_YJM1133` (`scerevisiae_<strain>_Sc_<strain>_v1`, the Duke 100-genomes assemblies) and `SCEREVISIAE_Y55` (`scerevisiae_Y55_Y55_Assembly_v2`, GCA_903819135.2).
- Yue 2017 author page, eight members each: `SCEREVISIAE_DBVPG6765_YUE2017`, `SCEREVISIAE_Y12_YUE2017`, `SCEREVISIAE_SK1_YUE2017` (`scerevisiae_<strain>_yue2017`). These carry `citation_key = yueContrastingEvolutionaryGenome2017` and no NCBI accession.

`verify_assembly_set` returned every member for all eleven on 2026-12-08. No genome class reads them and the ids are in no schema vocabulary (`schema.py` untouched), so `test_schema.py`'s registry-equals-vocabulary check excludes the eleven by name with the reason, as it does `PKUDRIAVZEVII_SD108` and `ECOLI_B_BL21_DE3`. `test_registry.py` pins each id to its literal and runs a resolve, verify and corrupted-copy case per set on a tmp tier.

## 2026.12.08 - The 2026-12-07 and 2026-12-08 deposits are read by genome classes

No constant changes. The comments on `ECOLI_B_BL21_DE3` and on the eleven yeast ids now name their readers: `EcoliBBL21DE3Genome` ([[torchcell.sequence.genome.ecoli.bl21de3]]), the seven classes bound by `ncbi_yeast_classes` ([[torchcell.sequence.genome.scerevisiae.ncbi]]) and the seven bound by `gff3_fasta_classes` over Y55 and the Yue 2017 sets ([[torchcell.sequence.genome.scerevisiae.gff3_fasta]]). The ids stay outside the schema's `AssemblySet`, as `PKUDRIAVZEVII_SD108` does: a vocabulary member is owed by the first loader that writes records against a set.

## 2026.12.08 - Derived-annotation sets: a role, a manifest field, fourteen ids

Three additions for FASTA-only assemblies that carry a lifted annotation ([[torchcell.sequence.genome.derived_annotation]]):

- `ROLE_DERIVED_ANNOTATION = "derived_annotation"` and `ROLE_DERIVED_ANNOTATION_REPORT = "derived_annotation_report"`. A lifted GFF never takes `ROLE_ANNOTATION`.
- `GenomeManifest.derived_annotations`, a list of `DerivedAnnotationRecord`, omitted from the JSON when empty so every manifest written before today serializes byte-identically. A validator requires the `derived_annotation` files and the records to match one to one by path, role and sha256. `GenomeManifest.annotation_origin` reads `released`, `derived` or `none` from the file roles.
- `SCEREVISIAE_DERIVED_ANNOTATION_SETS`, the fourteen ids deposited by `scripts/provision_yeast_derived_annotation.py` ([[scripts.provision_yeast_derived_annotation]]). They are a tuple and not fourteen constants because nothing names one of them yet: no genome class reads them, none is in `torchcell.candidates.gates.ANNOTATED_ASSEMBLY_SETS` or `READABLE_ASSEMBLY_SETS`, no host token resolves to one, and `schema.py` is untouched. Whether a derived annotation admits a host is the owner's open decision.

## 2026.12.10 - Two derived sets get names

`SCEREVISIAE_W303_ASM216351V1` and `SCEREVISIAE_YPH499_SCYPH499` name the two derived sets the W303 and YPH499 host tokens point at; the tuple `SCEREVISIAE_DERIVED_ANNOTATION_SETS` uses them and its order is unchanged. The comment above the tuple now says the host gate admits a host on these sets and flags it as derived ([[torchcell.candidates.gates]]). Neither id is an `AssemblySet` member, so `test_schema.py`'s registry-equals-vocabulary check excludes both by name with the reason; `schema.py` is untouched.

## 2026.12.10 - RM11-1a and DH10B sets

Two new set ids, both deposited and verified with `verify_assembly_set`:

- `SCEREVISIAE_RM11_1A = "scerevisiae_RM11-1a_ASM14936v1"`: GCA_000149365.1 (Broad, 2008), 17 unplaced scaffolds, Broad annotation (5,960 GFF gene rows). No paired RefSeq assembly. No host token points at it: the `RM11-1a` token still resolves to the Peter 2018 member AAA.
- `ECOLI_K12_DH10B = "ecoli_K12_DH10B_ASM1942v1"`: GCA_000019425.1 / GCF_000019425.1 (Durfee 2008), CP000948.1, read by `EcoliK12DH10BGenome`.
