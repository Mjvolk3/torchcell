---
id: tlb4ygzdaqp0cqvq6z32qmg
title: Strain_identity
desc: ''
updated: 1796790561728
created: 1796790561728
---

## 2026.12.08 - Name-free strain identity, the census of the dev stores, and the alias-table design

### What the module does

`torchcell/datamodels/strain_identity.py` gives a `StrainBackground` a `StrainIdentity`: a sha256 over `(assembly set, ploidy, mating type, sorted canonical edits)` that never reads the strain name. The canonical form is specified in the module docstring. Four decisions carry the design:

- **What an edit is** is taken from the served projection's field tuples in `torchcell/datamodels/identity.py` (`BACKGROUND_ALLELE_IDENTITY_FIELDS`, `INTEGRATED_CASSETTE_IDENTITY_FIELDS`), so there is one definition of genome content. The existing `strain_background_identity` projects `name` into its key; this module is the same projection with the name removed and absence typed.
- **A typed gap is not a known absence.** A gapped field enters the hash as `{"$gap": <field>}`, a field that has nothing to state enters as `null`. A background with no typed allele and a genotype string enters as one `untyped_genotype_statement` edit, and one whose genotype is itself gapped as one `unknown_genotype` edit, so neither hashes as the bare reference.
- **Equal hashes are an equivalence only between fully described identities.** With an unknown in the hash, equality means "not distinguishable from what was written". The census below is why: one hash of this kind carries 308 names.
- **Equal means equal as described.** An edit no source wrote down is invisible, and a loader that states no edit for a derivative strain describes the bare reference.

Tests: `tests/torchcell/datamodels/test_strain_identity.py`, 15 tests (order invariance for alleles and for cassettes, distinct edits, gap versus stated value for mating type and zygosity, known absence versus untyped statement versus unknown genotype, one strain under two names, a sourcing gap leaves the hash alone, an unplaced gap raises, an unknown subclass raises).

### What was measured

Script `experiments/database/scripts/strain_identity_census.py` ([[experiments.database.scripts.strain_identity_census]]), scan under slurm jobs 8922 (stores under 4 GB, 3 min 43 s), 8923 (4 to 40 GB, 4 min 31 s) and 8924 (the two Costanzo 2016 stores, 10 min 11 s), CPU only. No sampling: every record of every store was streamed through one read-only cursor. Results: `experiments/database/results/strain_identity_census.json` and `strain_identity_alias_table.json`.

| quantity | count |
|---|---|
| directories under `$DATA_ROOT/data/torchcell` | 360 |
| left out: deprecated or superseded copies | 16 |
| left out: no `processed/lmdb/data.mdb` | 26 |
| LMDB that is a JSON query dump, not a record store (`showcase_*`) | 2 |
| record stores scanned | 316 |
| record stores that could not be read | 0 |
| records streamed | 89,191,515 |
| distinct strain statements (per store) | 788 |
| distinct written names | 397 |
| distinct identities | 62 |
| of which fully described | 21 |
| alias groups (one fully described hash, several names) | 0 |
| indistinguishable groups (one hash with an unknown, several names) | 4 |
| collisions (one name, several hashes) | 6 |
| review candidates (one site hash, several hashes) | 3 |
| names some stores describe and other stores leave undescribed | 5 |

Stale stores were read without the schema that wrote them: the first scan (jobs 8914 and 8915) failed on `ValueError: 'growth_selection' is not a valid ReporterReadout`, an enum member a store carries and this checkout lacks, so the scanner now replaces every pickled torchcell enum by its plain value and validates the background against the current schema afterwards. Under that reader no background failed validation (status `background_invalid`: 0 of 788).

How each record's strain is stated, by records (each record is counted once):

| how the reference states the strain | records | share | stores | names |
|---|---|---|---|---|
| bare reference under its own name (`S288C`, `BW25113`, `KT2440`, ...) | 72,170,658 | 80.9% | 153 | 7 |
| background with typed edits, fully described | 7,928,395 | 8.9% | 33 | 14 |
| background with typed edits and a gapped mating type | 4,304,846 | 4.8% | 7 | 7 |
| bare reference under another strain's name, no edit stated | 2,258,165 | 2.5% | 82 | 23 |
| pre-`assembly_set` reference (old store format) | 1,738,405 | 1.9% | 9 | 5 |
| background with no typed edit, a genotype string or a genotype gap only | 789,859 | 0.9% | 40 | 352 |
| background with no edit and no gap under another strain's name | 1,187 | 0.0% | 6 | 3 |

**No alias group exists in the stores.** Not one fully described identity is carried under two names. The one known alias in the repository was collapsed by hand before it reached a store: `torchcell/datamodels/strain_background.py` records that the in-house Bioscreen strain has the thesis name `BY4742-iAID6` and Lian 2019 calls it `bAID`, and both `crispr_magic_lian2019` and `inhibitor_bioscreen_volk2021` store the name `bAID` (one identity `ad88579a`, 267,281 records, 2 stores). The second name is in a code comment and in no record.

**Collisions (6).** The three most instructive:

- `BW25113`, 3 hashes over 37 stores: the bare reference in 34 stores (`65024e1f`), a background with only a genotype string in `proteome_srm_set1_schmidt2016` (`caa6991b`), and a background whose genotype is a typed gap in the three Lamoureux 2023 stores (`f5ebbfbe`, on the MG1655 assembly set rather than the BW25113 one). One name, three different statements of what the strain is.
- `BY4743`, 2 hashes over 6 stores: Hoepfner 2014 states `MATa/MATalpha` (`e8cbc983`); Hillenmeyer 2008, Deutschbauer 2005 and Puddu 2019 gap the mating type (`4173318b`). Same five alleles, so the review-candidate key groups them. A sourcing difference, not two strains.
- `CEN.PK113-7D`, 2 hashes over 6 stores: the bare reference in 5 stores and, in `flux_blank2005`, a background that keeps the source's string `Mata MAL2-8c SUC2`.

The other three are `BY4741` (Gasch 2017 gaps the mating type that 9 stores state), `NCM3722` (the string `F+` against a gapped genotype) and `W3110` (bare reference against a gapped genotype on the MG1655 set).

**Indistinguishable groups (4).** These would be false aliases if an unknown hashed as an equivalence:

- `f5ebbfbe`, 308 names in 7 stores, 359,407 records: every background on the MG1655 set whose whole genotype is a typed gap. It holds `NCM3722`, `W3110`, `MC4100`, `JM109`, the `Hfr Cavalli x Keio` eSGA conjugant of Babu 2014 and Butland 2008, and the Lamoureux 2023 sample strains.
- `b7c8b8a9`, 7 names in 6 stores: KT2440 derivatives with a gapped genotype (`IY1452`, `CJ522`, `GB032`, `GB045`, `GB062`, `UWC1`, `WT_pCAR1`).
- `bf77c0bd`, 7 names in `putida_precise321_lim2022`, which share the string "engineered P. putida KT2440 strains with heterologous gene expression" (`GalactoseA5` to `XyloseA4`). Equal strings, seven strains.

**Names with no identity (27 names, 109 statements, 3,997,757 records).** Of the 109 statements, 13 are pre-`assembly_set` references in old-format stores, which pin no bytes to hash. The other 96 (26 names, 2,259,352 records) are a bare reference (90) or an edit-free background (6) whose name is not its reference strain: the record names a derivative and states none of its edits. The census withholds its identity; granting it the bare reference's hash would have aliased `BY4741`, `BY4742`, `BY4743`, `FY4`, `W303a`, `YJM789` and `S288C` to each other. `BY4741` alone is a bare reference in 41 stores (596,104 records) and a typed background in 10. `DH1` in the four Brunk 2016 stores is an edit-free `StrainBackground` on the MG1655 set with no gap, which the schema accepts.

### Where the paper's name lives today, and where it is lost

Measured, from the stores:

- `ReferenceGenome.strain`, which `StrainBackground.name` must equal, is the only reference-side field holding a strain name: 397 distinct values. It is one string per reference, so a store holds one name per strain and no second name.
- On the experiment side the name is on the perturbation. Nine genotype keys carry names: `strain_id` (56 stores), `strain_label` (47), `collection` (66), `isolate` (14), `segregant_id` (14), `engineered_background` (14), `peter_strain_id` (12), `strain_accession` (11), `background_role` (2). In 64 stores the reference is the bare deposited strain while the genotype carries per-strain names (306,761 distinct values summed over those stores): `smf_kuzmin2018` references `S288C` and holds 1,539 `strain_id` values such as `YAL048C_dma5203`; the two Costanzo 2016 double-mutant stores reference `S288C` over 20,705,612 records each and hold 10,858 `strain_id` values.
- `parents` and `genotype_statement` on a background hold other strains' names and the source's genotype string. They are present only where a background is (80 of 316 stores).
- The publication dict holds `doi` (309 stores) and `pubmed_id` (139 stores) and no citation key (0 stores), so a name's distinguisher today is a DOI, not a citation key.

Where it is lost:

- **At the loader, by normalization.** `bAID` for the in-house `BY4742-iAID6` is the measured case. A loader that joins two datasets by giving them one name discards the second name, which is the alias the table is for.
- **At the loader, by coining.** Names such as `3DeltaAlpha SGA MATa progeny (Y13206 x MATa xxxΔ::kanMX array)` and `Hfr Cavalli x Keio (K-12 BW25113) eSGA conjugant` are descriptions written in the loader, not a name a paper wrote; the stores do not mark which kind a name is.
- **At the reference, by the missing background.** 72.2 M records state the bare reference under its own name. Whether the experiment was run in that strain or in an unstated derivative is not recoverable from the record. Hypothesis (untested): most of the 65.6 M `S288C` records are BY-derived collections, as the SGA `strain_id` values suggest; no script here checks it.
- **Between the gate and the store.** `G2Host.written_as` and `edits_on_reference` (branch `feat/genome-ecoli-bl21de3`, `torchcell/candidates/verdict.py`) record the name a paper writes at admission time. They live on the candidate verdict; nothing copies them into a record. Read from that branch's code, not measured on a store.

### Derived index or graph node

**The alias table can be a derived index today, and it was built.** `strain_identity_alias_table.json` is that index: 4,240 store-seconds of scanning in total (the sum of the per-store wall times), 10 min 11 s for the longest job, no store written, no schema touched. It answers "which names carry this identity" and "which identities does this name carry" offline, with the guarantee stated per group.

**It cannot be queried in Cypher without graph work.** Read from `biocypher/config/torchcell_schema_config.yaml` and `CellAdapter._get_genome_nodes` (not run against the served store): the `genome` node has the scalars `species`, `strain`, `assembly_set` and its id is the sha256 of the whole reference dump, quotes included, so two datasets stating one strain are two nodes and the only alias query is a string match on `strain`, with no equivalence behind it.

Sketch of the graph form, additive in both files:

```yaml
strain identity:
    represented_as: node
    is_a: genome            # hypothesis: the Biolink parent needs its own review (principle 6)
    properties:
        assembly_set: str
        n_edits: int
        fully_described: bool
        canonical: str      # the hashed JSON, so the node verifies itself

genome to strain identity:
    represented_as: edge
    source: genome
    target: strain identity
    properties:
        written_name: str   # the name as the source wrote it
        doi: str            # the distinguisher; a citation key once records carry one
```

The node id is `StrainIdentity.sha256`. Alias query: `MATCH (:Genome {strain: $name})-[:GenomeToStrainIdentity]->(s)<-[e:GenomeToStrainIdentity]-(g) WHERE s.fully_described RETURN e.written_name, e.doi`. A collision is a name whose genome nodes reach two identity nodes. Not run; the labels follow BioCypher's naming as the yaml suggests.

Cost, with what is known and what is not:

- No change to `schema.py` or `pydant.py`: the identity is computed from fields the records already hold, so no schema-change record and no served closure moves. Measured in the sense that this PR adds the module with neither file edited.
- A new node class, a new edge class and two new `CellAdapter` methods. [[torchcell.knowledge_graphs.incremental-admission]] states that new classes and new adapter methods are additive.
- Hypothesis (untested): it can go in by incremental import. The edge runs from an EXISTING genome node to a NEW identity node, and the admission note records that an increment is refused only when both endpoints of a relationship already exist. But the increment pipeline is per dataset (`DATASET_CLASS`), and this is one graph-wide derived layer, so a new increment mode would have to be written and rehearsed.
- Putting the hash on the genome node as a property instead is NOT additive: it changes an existing node class's property set, which the admission check blocks, so it is a full rebuild.
- At the next full rebuild the two classes cost nothing extra. Hypothesis (untested): the added CSV is on the order of the 62 identity nodes and one edge per genome node.

**The measured coverage says the graph node is premature.** A node keyed by identity would today carry 0 alias groups, and 80.9% of records would attach to seven bare-reference nodes. The graph form pays off once backgrounds are stated.

### A cross-loader collision test that runs at test time

Prototype, measured: `experiments/database/scripts/strain_identity_loader_backgrounds.py` ([[experiments.database.scripts.strain_identity_loader_backgrounds]]) imports every module under `torchcell.datasets`, calls each zero-argument function annotated to return a `StrainBackground`, and hashes the result. No store is read and it runs in seconds. Result (`strain_identity_loader_backgrounds.json`): 41 backgrounds hashed, 9 functions skipped because they take an argument, 30 names, 31 identities, 17 fully described, 2 collisions (`BY4741`, `BY4743`, the same two the stores show), 0 alias groups, 1 indistinguishable group (`NCM3722` with the eSGA conjugant), 2 edit-free backgrounds named other than their reference (`brunk2016.host_background` `DH1`, `jackson2020.fy_background` `FY4/FY5`).

The test, in `tests/torchcell/datasets/`, would assert over that same enumeration:

1. Every name with two hashes is in a committed acknowledgment table that gives each hash its distinguisher (the citation key) and the reason. Today that table has two entries. A third collision fails the build until it is resolved or acknowledged.
2. Every fully described hash with two names is in a committed alias table. A new alias is then a reviewed fact rather than an accident, and a loader edit that silently breaks one fails.
3. No background states zero edits, with no gap, under a name that is not its reference strain. Today two do.
4. No two names share a hash that carries an unknown, unless acknowledged (today one group).

Its limit, measured: it sees 41 backgrounds, while the stores hold 525 background statements in 80 stores, because 9 constructors take arguments and others build backgrounds inline. Hypothesis (untested): a `strain_backgrounds()` classmethod on each loader, returning every background it can emit, would close that gap without a store read.

### Recommended first step

1. Land this module and the census as the derived index (this PR). It changes no served object.
2. Add the cross-loader test with its two acknowledged collisions, so the alias and collision tables are under review from now on.
3. Make the name a record rather than a join key. The stores show the alias was lost exactly where a loader made two names equal. The rule: `name` is what the source wrote, verbatim, and equivalence is the hash. For `inhibitor_bioscreen_volk2021` that means storing `BY4742-iAID6` on the same `baid_background()` alleles, which makes the first measured alias group (`bAID` and `BY4742-iAID6`, one hash). That changes a served record's dump, so it goes through the admission check as a rebuild of that dataset.
4. State the 82 stores' missing backgrounds (bare reference under another strain's name, 2,258,165 records) and source the mating types that split `BY4741` and `BY4743`. Each is a loader revision with a quote.
5. Extend the identity from the background to the constructed strain, `(background identity, sorted canonical perturbations)`, since 64 stores keep the strain's name on the perturbation. Hypothesis (untested): that is where cross-paper aliases of collection strains would appear; this PR does not measure it.
6. Add the graph node at the full rebuild that follows, when there are alias groups for it to serve.

### What this does not establish

- The identity covers the background only. A deletion strain's own edit is in `Genotype` and is not hashed here.
- Zero alias groups is a statement about what the stores describe, not about biology. Hypothesis (untested): many of the 397 names are the same physical strains.
- `judge_unstated_edits` in the census reads the name to withhold an identity and errs toward withholding: `MG1655 (EQ353)` in `proteome_mori2021`, plausibly a stock number of the reference itself, loses its identity too.
- The Cypher sketch and the incremental-import route were not run.
