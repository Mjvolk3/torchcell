---
id: sb9mko8qpj34pjl1yy97i33
title: Carruthers2025
desc: ''
updated: 1791383735616
created: 1791383735616
---

## 2026.10.07 - The first P. putida loader: CRISPRi isoprenol titer and its proteome panel

`torchcell/datasets/pputida/carruthers2025.py` serves rank 6 of the fifty bacterial rows
([[plan.bacteria-ontology-genome]] section 4): Carruthers et al. 2025, "Automation and
machine learning drive rapid optimization of isoprenol production in Pseudomonas putida"
(Nat Commun, doi:10.1038/s41467-025-66304-8, PMID 41390487, PMC12748988), citation key
`carruthersAutomationMachineLearning2025`.

Two dataset classes, because `ExperimentDataset.transform_item` validates against ONE
`experiment_class`:

| class | family | records | references | gene set |
|---|---|---|---|---|
| `IsoprenolTiterCarruthers2025Dataset` | `ProductTiterExperiment` | 465 | 7 (one per DBTL cycle) | 126 |
| `ProteomeCarruthers2025Dataset` | `BacterialProteinAbundanceExperiment` | 19 | 1 | 20 |

The titer gene set is 121 guide targets plus the 5 pIY670 pathway tokens; the proteome
gene set is 14 off-target guide targets plus `PP_0815` plus the 5 tokens.

### What each record is

`genome_reference` is `assembly_reference("KT2440", background=chassis_background(genome))`:
species *Pseudomonas putida*, strain `IY1449b`, assembly set `pputida_KT2440_ASM756v2`,
GenBank accession `GCA_000007565.2`. The pin survives serialization because both
bacterial reference classes re-annotate `genome_reference` to `AssemblyReferenceGenome`
(the caveat in [[torchcell.datamodels.bacterial-perturbation-ontology]]), which a
data-gated test asserts on a real dump.

Everything above the chassis is a perturbation in `Genotype`:

- five `HeterologousPathwayPerturbation`, one per pIY670 gene, so `IY1449b` plus the
  pathway IS the production strain `IY1452b`;
- one `BacterialCrisprInterferencePerturbation` per guide target, carrying
  `CrisprConstruct(effector="dCas9", guide_sequence=None, n_guides=1)`;
- in the proteome family only, a `BacterialDeletionPerturbation` for the chromosomal
  `PP_0815` knockout its panel was built in.

### Sourcing: the chassis genotype table

Two mirrored statements of `IY1449b` disagree, and both are kept as `provenance` quotes
on the background rather than one being preferred.

- Methods, `paper.md` sha256 `ca9a8a2593d2ae3ab3bacfb767e797ece2bdaa0228a4f798f1c38e1af73ef88d`:
  "The selected chassis strain, P. putida IY1449b, has the in-frame deletions ΔphaABC,
  ΔmvaB, ΔhbdH, and 4,538,575Δ86,812 (Δzwf, ΔglZ, and ΔliuC) for improved isoprenol
  titers"
- Fig. 2 caption, same bytes: "Validated sgRNA arrays were then dispensed with
  electrocompetent P. putida IY1449b (ΔphaABC, ΔmvaB, ΔhbdH, ΔldhA, ΔzwfB, ΔgntZ, and
  ΔliuC) cells harboring pIY670 again using the ECHO 550."
- Supplementary Table 2, `si/si1.md` sha256 `2f83cfecc539e6607e33c51c420fb0be95c335a494cba6ef485eb5cb627ea0a5`,
  row `IY1449b` / `JBx_273364`: "KT2440 ΔphaABC, ΔmvaB, ∆hbdH, 4,538,575 Δ86,812". This
  string is stored verbatim as `genotype_statement`.

What reconciles the two lists is measured on `GCA_000007565.2`, not chosen. The stated
span 4,538,575 plus 86,812 bp is 4,538,575..4,625,386, and it contains `PP_4042` (zwfB,
4,554,991..4,556,496), `PP_4043` (gntZ, 4,556,493..4,557,476) and `PP_4066` (liuC,
4,590,930..4,591,745) entirely, while the bare symbol `zwf` resolves to `PP_5351` at
6,099,177, well outside it. So the Methods' `zwf` is the caption's `zwfB` and its `glZ`
is `gntZ`. `ldhA` resolves to `PP_1649` at 1,840,974, also outside the span, which is
consistent with the Methods omitting it and the caption listing it separately; it is
typed on the caption's authority and that is said here rather than hidden.

Eight typed `BacterialBackgroundAllele` entries, each `full_deletion` with
`functional=False`, each locus resolved by the genome from the SOURCE's own symbol:

| symbol | locus | designation | deleted_span | named by |
|---|---|---|---|---|
| phaA | `PP_5003` | ΔphaABC | none | both lists |
| phaB | `PP_5004` | ΔphaABC | none | both lists |
| mvaB | `PP_3540` | ΔmvaB | none | both lists |
| hbdH | `PP_3073` | ΔhbdH | none | both lists |
| ldhA | `PP_1649` | ΔldhA | none | Fig. 2 caption only |
| zwfB | `PP_4042` | ΔzwfB | 4,538,575..4,625,386 | Fig. 2 caption (Methods' `zwf`) |
| gntZ | `PP_4043` | ΔgntZ | 4,538,575..4,625,386 | Fig. 2 caption (Methods' `glZ`) |
| liuC | `PP_4066` | ΔliuC | 4,538,575..4,625,386 | both lists |

### The two gaps in that background, and why neither is a ProvenanceGap

- **The span removes 57 annotated genes, and the source names three.** Measured: 57 gene
  features of `GCA_000007565.2` lie entirely inside 4,538,575..4,625,386. The other 54
  removed loci carry no allele record.
- **`phaC` is not a gene symbol of this assembly.** `phaA` and `phaB` resolve;
  `resolve_gene_name("phaC")` returns `retired`. The third gene of ΔphaABC therefore gets
  no locus, and borrowing a neighboring tag would be exactly the cross-strain inference
  decision D9 refuses.

Neither is typed, because `ProvenanceGap` must name a field that is `None` and these are
missing ROWS, not missing fields. Both survive verbatim in `genotype_statement`, and the
loader asserts at build time that `phaC` still fails to resolve, so the day the
annotation gains the symbol the build stops and says so.

### Sourcing: the pIY670 pathway, corroborated by the released proteomics

The part composition is a verbatim cell of Supplementary Data 3 (`si/si6.xlsx` sha256
`e6704d6176d61c76f12243e8248bcff0767d7d57c6a0737da07d5574072c4759`), plasmid `pIY670`
`JBx_264945`: `pRK2-Kan-araC-PBAD-MvaSEf-MvaEEf-TrpoH-Ptrc1-O-MKMm-PMDScHKQ-AphA`.

`source_organism` is NOT read off the `Ef` / `Mm` / `Sc` suffixes. Every part has a
measured UniProt entry in the Source Data proteome sheet, and the organism mnemonic in
`Protein.Names` agrees with its suffix:

| stored identifier | `Protein` symbol | `Protein.Group` | `Protein.Names` | `source_organism` | promoter |
|---|---|---|---|---|---|
| `MvaSEf` | Mvas | Q9FD71 | `HMGCS_ENTFL` | Enterococcus faecalis | PBAD |
| `MvaEEf` | Mvae | Q9FD70 | `Q9FD70_ENTFL` | Enterococcus faecalis | PBAD |
| `MKMm` | Mvk | Q8PW39 | `Q8PW39_METMA` | Methanosarcina mazei | Ptrc1-O |
| `PMDScHKQ` | Mvd1 | P32377 | `MVD1_YEAST` | Saccharomyces cerevisiae | Ptrc1-O |
| `AphA` | Apha | P0AE22 | `APHA_ECOLI` | Escherichia coli | Ptrc1-O |

`MVD1_YEAST` independently agrees with the Methods' own statement, "The base pathway
(Fig. 1a) is an engineered mevalonate (MVA) pathway with a promiscuous mevalonate
decarboxylase (PMD\*) from S. cerevisiae ... thereby bypassing isopentenyl diphosphate
(IPP-Bypass)", which is also where `variant="HKQ"` and the pathway name come from. The
mnemonic to species expansion is UniProt's controlled vocabulary.

`systematic_gene_name` is the VERBATIM plasmid part token, because that is the identifier
a mirrored file states; an organism-qualified name such as `Efa:mvaS` would be a rewrite.
The loader asserts each token is a substring of the quoted description, so a quote edit
cannot silently orphan an identifier.

The promoter assignment is READ from the part order, not stated in prose: `araC-PBAD`
precedes MvaSEf and MvaEEf, the `TrpoH` terminator closes that operon, and `Ptrc1-O`
opens the next. The arabinose induction corroborates PBAD independently ("Isoprenol
pathway genes were induced after 8 h by the addition of L-arabinose").

`copy_number` is 1.0, meaning one cassette copy per gene. The pRK2 plasmid's copy number
is not stated anywhere in the release.

### Sourcing: the titer column, n_samples and the uncertainty type

The loader consumes the Source Data workbook, `41467_2025_66304_MOESM9_ESM.xlsx`, sha256
`1b3a7ab5f165386ba1c11e8873c397e7b03f5189274c0a423c5c60dd3616c1c7`, sheet **`Figure 4b`**,
column **`isoprenoli titer (mg/L)`** (the typo is the source's), with `Line Name`, `cycle`,
`is_control` and `pass filter?`.

- **`n_samples`**, Methods "Statistics & reproducibility", verbatim: "All strains were
  cultured as biological triplicates $\left( n = 3 \right)$ ." So `sample_unit` is
  `biological_replicate`. Each record stores the replicate count it actually has, which
  is 3 for 458 strains and 6 for seven of them.
- **Uncertainty TYPE**, same section, verbatim: "With the exception of the
  box-and-whisker plot in Fig. 4d, all error bars represent standard deviation." So
  `titer_uncertainty_type = sample_sd` and `titer_se = SD / sqrt(n)`. The loader reads no
  value from Fig. 4d.
- **Quantification**, verbatim: "Isoprenol from BioLector experiments was detected using
  gas chromatography-flame ionization detection (GC-FID; Agilent Technologies, Santa
  Clara, CA)." stored as `quantification_method`.
- **Yield and productivity** are four typed `ProvenanceGap`s with reason
  `not_reported_by_primary`: the campaign released neither.

### The unit decision: mg/L stored verbatim as ug/mL

`ConcentrationUnit` has no `mg/L` member (`M`, `mM`, `uM`, `nM`, `percent_v/v`,
`percent_w/v`, `ug/mL`, `g/L`, `pH`). 1 mg/L is exactly 1 ug/mL, so the released number
is stored unchanged under the numerically identical unit rather than divided by 1000.
Adding `mg_per_l` to `ConcentrationUnit` would read better, but that enum is in every
served dataset's closure, so it is a rebuild decision and is raised in the PR instead.

### Identifier reconciliation, both families

**Titer family, 121 distinct guide targets:**

| status | count |
|---|---|
| current | 121 |
| renamed | 0 |
| non_gene_feature | 0 |
| retired | 0 |
| ambiguous | 0 |

Layers: locus tag 121, old locus tag 0, RefSeq locus tag 0, gene symbol 0, gene synonym
0, not found 0. Remapped 0, kept on collision 0, outside namespace 0. Resolved fraction
1.000, and `MIN_RESOLVED_FRACTION = 1.0` so a future annotation change stops the build
rather than quietly degrading.

**Proteome family, 1,501 distinct `Protein` keys:**

| status | count |
|---|---|
| current | 497 |
| renamed | 928 |
| non_gene_feature | 0 |
| retired | 75 |
| ambiguous | 1 |

Layers: locus tag 497, gene symbol 929, not found 75. Remapped 1,425, kept on collision
0, outside namespace 76, ambiguous `Asd` with candidates (`PP_1989`, `PP_1992`). Resolved
fraction 0.9494, and `MIN_RESOLVED_FRACTION = 0.94`.

The sheet's `Protein` column mixes `PP_` tags with title-cased UniProt gene symbols
because the search database was built that way. Methods, verbatim: "The database used in
the DIA-NN search (library-free mode) included the latest P. putida KT2440 Uniprot
proteome FASTA sequences in addition to the protein sequences of heterologous proteins
and common proteomic contaminants." Measured organism mnemonics in the released sheet:
PSEPK 89,460 rows, HUMAN 240, ENTFL 120, and 60 rows each of KLEPN, PIG, ECOLI, YEAST,
METMA and STRP1.

### Drops

**Titer family: zero.** Every one of the 1,416 released non-control cultures is in a
record. The 90 control cultures are the per-cycle `phenotype_reference`, not records.

The authors' per-strain CRISPRi proteomics filter is carried in
`preprocess/pass_filter.csv` and is deliberately NOT on the record: it reports whether
the DESIGNED knockdown was REALIZED, and no certainty axis exists to type that on a
perturbation (memory `designed-vs-realized-perturbation-material-entity`). The paper is
explicit that the filter shaped only model training: "Data used to train the active
learning model was filtered according to the method above; however, no data was excluded
in our analysis." Measured: 208 of the 465 strains pass, by cycle 68/121, 29/57, 12/59,
20/54, 22/57, 42/58, 15/59.

**Proteome family: no sample is dropped; 77 of 1,501 protein KEYS are**, listed with
their accessions and descriptions in `preprocess/dropped_protein_keys.csv`, leaving 1,424
in every record's abundance map:

- 76 keys that are no locus of the pinned assembly: the pathway proteins (`Mvas`, `Mvae`,
  `Mvk`, `Mvd1`), the `Cas9` effector, the `Neo` resistance marker, the four human
  keratins `Krt1`, `Krt2`, `Krt9`, `Krt10`, and about 65 host proteins whose UniProt
  symbol spelling the GenBank annotation does not carry (`Acsa1`, `Aroa`, `Bama`, ...).
- `Apha`, which DOES resolve but which the released sheet files under one symbol for two
  distinct protein groups: the heterologous `APHA_ECOLI` (P0AE22) and a native
  `Q88C43_PSEPK`. The key names two proteins, so its abundance cannot be attributed.
  `Asd` (Q88LE2 / Q88LE4) is the other merged key and is also in the 76.

A released Top3 value of 0 is kept verbatim. The companion percent-abundance column
floors those cells at 1e-05; the loader imputes nothing.

### Record counts, and why they differ from the abstract's

The paper reports "472 unique strains (125 single perturbations and 347 combinations) in
triplicate". 472 is the 1,416 non-control cultures divided by three. Grouping by
`(construct, DBTL cycle)` gives **465** strains, because seven carry SIX replicates
(R1-R6) rather than three: `PP_0812`, `PP_0813`, `PP_4678`, `PP_4679` in DBTL0 and
`PP_0814_PP_4192`, `PP_0814_PP_4862`, `PP_2137_PP_4189` in DBTL1. 465 plus 7 is 472 only
under the divide-by-three reading. Guide-count histogram over the 465: 123 one-guide, 136
two, 168 three, 38 four.

Two DBTL0 constructs are named `PP_1607_NT1` and `PP_4194_NT2`: one target plus a
non-targeting filler guide occupying an array position. The filler perturbs no gene, so
those records carry one CRISPRi perturbation and the token is recorded in
`preprocess/pass_filter.csv`.

### Build-time cross-source assertions, all measured to hold

1. `Figure 1D` and `Figure 4b` are the same 1,506 rows in the same order with
   bit-identical titers. The loader refuses any disagreement.
2. `Figure 3a`'s released per-target mean equals the mean over that target's DBTL0
   replicates for all 119 joinable targets, worst |diff| 3.3e-8 mg/L.
3. Supplementary Data 1's `Mean isoprenol titer (mg/L)` agrees for all 118 of its
   name-joinable targets within its own two-decimal rounding, worst |diff| 0.005 mg/L.
4. `Figure 2c`'s control titers equal `Figure 4b`'s control rows exactly in DBTL1 to
   DBTL6 and to 3.3e-6 mg/L in DBTL0, which the two sheets export at different precision.
5. Control counts match the Fig. 2 caption, verbatim: "In DBTL0, the control strain was
   cultured across plates $( n = 1 8 )$ while subsequent cycles had three control strains
   per plate $( n = 1 2 )$ )." Measured 18, 12, 12, 12, 12, 12, 12.

**One cross-source disagreement, kept as a finding:** `PP_3365` is a DBTL0 guide target in
the Source Data but is absent from Supplementary Data 1's 120-row target table, so that
table covers 120 of the 121 targets screened.

**A second, smaller one:** Supplementary Data 1 marks 65 of its 120 targets as passing
the DBTL0 filter (49 passed and unused after DBTL2/3, 16 passed and used), while the
Methods state "Filtering resulted in 67 validated sgRNA targets." The two numbers are
reported as found and nothing is reconciled.

### Control reproducibility, measured

`preprocess/cycle_controls.csv`:

| cycle | n | mean (ug/mL) | SD | CV % |
|---|---|---|---|---|
| DBTL0 | 18 | 169.766 | 19.851 | 11.69 |
| DBTL1 | 12 | 154.402 | 10.195 | 6.60 |
| DBTL2 | 12 | 156.733 | 15.693 | 10.01 |
| DBTL3 | 12 | 168.831 | 16.776 | 9.94 |
| DBTL4 | 12 | 152.855 | 7.047 | 4.61 |
| DBTL5 | 12 | 163.020 | 9.027 | 5.54 |
| DBTL6 | 12 | 155.195 | 8.900 | 5.73 |

The paper claims "our controls showed only a $5 \mathrm { - } 1 0 \%$ coefficient of
variation of isoprenol titer across all cycles". That band holds for DBTL1 to DBTL6
(4.61 to 10.01 percent); DBTL0's 18 control cultures give 11.69 percent.

### Environment

The shared `media.M9_NREL_CARRUTHERS2025` object (see [[torchcell.datamodels.media]],
2026.10.07), 24 C, 48 h, aerobic, with L-arabinose at 2 g/L as a
`SmallMoleculePerturbation`. Quotes: "Cultures were grown at $2 4 ^ { \circ } \mathrm { C
}$ and shaken at 1000 RPM without humidity control as batch experiments." and "Isoprenol
pathway genes were induced after 8 h by the addition of L-arabinose to a final
concentration of ${ 2 \mathrm { g } } / { \mathrm { L } }$ . Following $4 8 \mathrm { h }$
of production ...".

**It is a plain `Environment`, not a `CultureEnvironment`, and that is a schema finding
rather than a preference.** `Experiment.environment` is annotated `Environment` and
pydantic serializes by the declared type, so a `CultureEnvironment` placed there keeps
`culture_format` as a python attribute and dumps WITHOUT it, with no error anywhere. A
test pins both halves of that behavior. The vessel ("48-well BioLector flower plate"),
the 1.5 mL working volume, the 1000 RPM shaking and the 48 h endpoint are therefore
recorded in the module's `CULTURE_FORMAT` sourced value and here, and the fix is to
narrow `ProductTiterExperiment.environment` (raised in the PR, not taken in this branch).

Two more environment facts are recorded here rather than typed, because `ProvenanceGap`
requires the gapped field to be `None` and `perturbations` is set:

- the production culture's kanamycin and gentamicin concentrations are not stated; the
  Methods give 50 ug/mL kanamycin and 10 ug/mL gentamicin for the LB and passaging steps
  only;
- `aerobicity="aerobic"` is read from a flower plate shaken at 1000 RPM under a
  gas-permeable seal; the source never uses the word.

`isoprenol` has no row in the committed `compound_identity_table.json`, so
`resolved_compound("isoprenol")` returns the canonical name with a typed
`ProvenanceGap` on `inchikey`. Curating the row needs a PubChem call against the
committed input lists and is a human act; it is raised in the PR.

### The proteome arm: what is loaded, and what is blocked

The 472-strain campaign proteome is NOT in the mirror. It lives in seven PRIDE projects of
raw DIA files, one per cycle, all enumerated in the raw mirror's `si_data_sources`:
PXD063733 (DBTL0), PXD063737 (DBTL1), PXD063738 (DBTL2), PXD063740 (DBTL3), PXD063743
(DBTL4), PXD063744 (DBTL5), PXD063746 (DBTL6). No loader consumes raw spectra, so none is
deposited.

The processed campaign proteomics is in Dryad `10.5061/dryad.gtht76hzh`:
`CRISPRi_automation_Pputida_proteomic_Top3_peptide_quantification_method_data.csv`
(29,700,365 B), `CRISPRi_automation_Pputida_proteomic_metadata.csv` (333,287 B) and
`README.md` (5,768 B). **It is not scriptable.** Measured 2026-10-07: `datadryad.org`
serves an Anubis JavaScript proof-of-work challenge on the public
`/downloads/file_stream/<id>` route (HTTP 200, challenge page) and HTTP 401 "Unauthorized,
must have current bearer token" on `/api/v2/files/<id>/download`. The file listing itself
(`/api/v2/versions/383277/files`) IS readable, which is how the three names and sizes
above were measured. Manual recipe, recorded in the mirror's `si_expected`: open
`https://doi.org/10.5061/dryad.gtht76hzh` in a browser, solve the challenge, use
"Download dataset", then deposit the three files under `data/dryad/` with
`RetrievalMethod.manual_browser` and the sha256 of the bytes that arrive.

What IS loaded is the only per-protein, per-replicate abundance matrix the Source Data
carries: sheet `Supplementary Figure 13abc`, 90,180 cells over 20 samples, 3 replicates
and 1,501 protein groups. Column consumed: **`Top_3pep_counts_mean`**, with
`measurement_type="dia_nn_top3_peptide_signal_mean"`. Methods, verbatim: "The Top3 method,
which is the average MS signal response of the three most intense tryptic peptides of each
identified protein, was used to plot the quantity of targeted proteins in the samples".

The panel is the PP_0815 off-target study: 18 samples over the 14 candidate targets of
Supplementary Table 1 plus `JBEI_PP_0815_Target_48hr` and `JBEI_PP_0815_NT_48hr`. The
non-targeting control is the `phenotype_reference`; the other 19 are records.
`PP_0977` appears three times, `PP_1638` three times and `PP_3416` once with a plate
suffix, because "These strains were cultured three times owing to poor transformation
efficiency." Each is an independent culture of the same genotype and is kept as its own
record, never averaged.

`n_samples` for this family, Supplementary Fig. 13 caption, verbatim: "All strains were
cultured in triplicate $( \mathsf { n } = 3 )$ and error bars represent standard
deviation." The loader asserts every (sample, protein) cell has exactly three replicates.

The panel's background is the chromosomal `PP_0815` knockout. The main text writes it
"IY1452b ΔPP_0815" and the SI caption writes the same strain as "sgRNA expressed in
IY1449b ΔPP_0815"; both mean `IY1449b ΔPP_0815` carrying pIY670, since Supplementary
Fig. 13d reports isoprenol titers for these strains.

### Raw mirror

`$DATA_ROOT/torchcell-raw/carruthersAutomationMachineLearning2025/` with a
`torchcell.literature.manifest.Manifest`:

| path | role | bytes | sha256 |
|---|---|---|---|
| `si/41467_2025_66304_MOESM9_ESM.xlsx` | `si_data` | 10,916,318 | `1b3a7ab5f165386ba1c11e8873c397e7b03f5189274c0a423c5c60dd3616c1c7` |
| `si/41467_2025_66304_MOESM4_ESM.xlsx` | `si_data` | 20,093 | `236c8dc5d3b18b7a459f69a6812efa534bba13cd49e20e1a89a01b7371d1e54b` |

Both carry a `RetrievalRecord` with `method=pmc_cloud`,
`retriever="torchcell.literature.retrieve.pmc_cloud_object"` and
`params={"key": "PMC12748988.1/<file>"}`. The retrieval was re-run on 2026-10-07 and
reproduced both digests exactly, which also reproduces the digests the literature mirror
recorded for `si/si9.xlsx` and `si/si4.xlsx`. Only these two files are deposited, because
they are the ones the loaders consumed for the first successful build; Supplementary Data
2 to 4 stay in the literature mirror and are quoted from there.

Supplementary Data 4 is deliberately not joined against: it lists the DBTL1 to DBTL6
CRISPRi arrays but covers cycles 1 and 3 to 6 only (360 rows, 287 distinct construct
names, no DBTL2), so the Source Data's own `cycle` column is the authority.

### Verification, L0 to L4

Run by `tests/torchcell/datasets/pputida/test_carruthers2025.py` (also runnable as a
script, which prints the table below). There is no `run_product_titer` runner in
`torchcell/verification/runners.py` yet; that belongs to plan step 6 and the exact
addition is named in the PR.

```
=== isoprenol titer ===
  [PASS] L0 structural: 465 records validated
  [PASS] L1 count: observed 465, expected 465
  [PASS] L2 value_fidelity: 465 titers finite and >= 0
  [PASS] L2 value_fidelity: 465 uncertainties finite and >= 0
  [PASS] L2 cross_method: 465 pairs agree within 1e-09 (titer_se == SD/sqrt(n))
  [PASS] L3 titer_unit_is_the_sources_mg_per_l_as_ug_per_ml
  [PASS] L3 every_genotype_carries_the_five_pathway_genes
  [PASS] L4 single_guide_titer_vs_supplementary_data_1: 120 overlapping entities agree within 0.005
=== proteome ===
  [PASS] L0 structural: 19 records validated
  [PASS] L1 count: observed 19, expected 19
  [PASS] L2 value_fidelity: 27056 values finite and >= 0
  [PASS] L2 cross_method: 19 pairs agree within 0.0 (1424 keys per record)
  [PASS] L3 every_protein_key_is_a_kt2440_locus_tag
  [PASS] L3 every_sample_is_a_biological_triplicate
  [PASS] L4 stored_target_profile_vs_released_sheet: 1424 overlapping entities agree within 1e-06
```

The titer L4 joins the built store to Supplementary Data 1, a DIFFERENT released file
from the one the loader reads. All 120 of its targets join a single-guide record, two more
than the construct-name join reaches, because `PP_1607` and `PP_4194` are released only
under the filler names `PP_1607_NT1` and `PP_4194_NT2` whose filler guide is not a
perturbation.

### Build

```bash
python -m torchcell.database.build_dataset_lmdb --dataset IsoprenolTiterCarruthers2025Dataset
python -m torchcell.database.build_dataset_lmdb --dataset ProteomeCarruthers2025Dataset
```

Both wrote `preprocess/build_manifest.json` with a 49-symbol closure, and both read
`fresh` with empty drift under `torchcell.provenance.build_manifest.check_all`. No KG
build was run and nothing under `$DATA_ROOT/database/` was touched.

### Open items for the owner

1. `ConcentrationUnit` has no `mg/L`. Adding it is additive but the enum is in every
   served closure, so it is a rebuild decision.
2. `ProductTiterExperiment.environment` and the other bacterial pairs should narrow to
   `CultureEnvironment`, or the fermentation vessel and volume cannot be stored.
3. `isoprenol` needs a `compound_identity_table.json` row, which means a line in
   `torchcell/datamodels/compound_identity_inputs/` and a human-run PubChem curation.
4. A `run_product_titer` / `run_bacterial_protein_abundance` verification runner, so the
   levels above run from `run_all` instead of from this dataset's test file.
5. The Dryad deposit needs a manual-browser retrieval before the full 472-strain proteome
   can be loaded.

## 2026.10.07 - Open item 4 closed: both families verify from run_all

The L0-L4 batteries printed above no longer live in
`tests/torchcell/datasets/pputida/test_carruthers2025.py`. They are
`carruthers2025.titer_report` and `carruthers2025.proteome_report`, reached through
`carruthers2025.verify_build(dataset_root, data_root, family=...)` the way the de Siqueira,
Kang, Lim and Caglar releases reach theirs, and
`torchcell.verification.runners.run_product_titer` /
`run_bacterial_protein_abundance` call them from `run_all`. Details, the full passing
output and the design reasons: [[torchcell.verification.runners]], 2026.10.07.

What changed in the levels themselves, all of it strictly additive:

- The titer L0-L3 now come from the new shared family verifier
  `torchcell.verification.product_titer.verify_product_titer_dataset`, so the unit decision,
  the `titer_se == SD/sqrt(n)` identity at 1e-9, the pathway-gene count and the product are
  checked the same way for every titer dataset. Two rules are new here: an uncertainty
  number and its type must both be stored or both be typed gaps, and the same for the
  replicate design.
- `strain_count_reconciles_with_the_papers_472` asserts the reconciliation this note
  documents rather than accepting either number: 465 strains plus the seven with six
  replicates is the paper's 472.
- The proteome family's `every_protein_key_is_a_kt2440_locus_tag` prefix check is replaced
  by the runner's `protein_and_perturbed_locus_containment_assembly`, which checks the 1,424
  keys and the perturbed host loci against the KT2440 locus universe read from the pinned
  assembly, and by `every_record_carries_the_same_protein_keys` for the per-record key set.
  The prefix check could not have caught a `PP_` tag the annotation does not carry.

**Item 2 is closed, and the statement above it is now stale.** The section "Environment"
says a `CultureEnvironment` placed in `ProductTiterExperiment.environment` dumps without its
culture-protocol slots, because the field was annotated `Environment`. It is annotated
`CultureEnvironment` now, and the built store carries the vessel: record 0's
`experiment.environment.culture_format` reads `vessel="48-well BioLector flower plate"`,
`working_volume_ul=1500.0`, `shaking_rpm=1000.0`, `endpoint="fixed_duration"`, with its own
`provenance` quote attached. Measured by reading the dev store read-only on 2026.10.07.
Items 1, 3 and 5 stand.

## 2026.10.08 - Four unstored titer panels and the overexpression proteome

Ranks 2 and 3 of [[plan.bacteria-si-phenotype-audit-pputida]]. Both dataset classes are
EXTENDED rather than joined by new ones, because the records are the same two experiment
classes and `GeneAdditionPerturbation` and `BacterialDeletionPerturbation` were already in
both datasets' 49-symbol schema closures (read off
`preprocess/build_manifest.json`). No adapter module, conf yaml,
`dataset_adapter_map` entry, `kg_bacteria.yaml` entry or adapter-case row changes, and the
`len(dataset_adapter_map) == 84` and `len(BACTERIAL) == 33` pins hold untouched. For the
served graph this is a superset admission, not a rebuild, and that is MEASURED rather than
argued. Comparing the retired LMDB against the rebuilt one key by key, by sha256 of the
serialized record:

| family | old keys | new keys | shared | byte-identical | changed | added | removed |
|---|---|---|---|---|---|---|---|
| titer | 465 | 502 | 465 | **465** | **0** | 37 | 0 |
| proteome | 19 | 21 | 19 | **19** | **0** | 2 | 0 |

No served record would be updated or deleted, which is exactly what incremental import
cannot do and what the admission check asks about.

| family | before | added | after |
|---|---|---|---|
| `IsoprenolTiterCarruthers2025Dataset` | 465 | **37** | 502 |
| `ProteomeCarruthers2025Dataset` | 19 | **2** | 21 |

### What each panel contributes

| sheet | records | references | what one record is |
|---|---|---|---|
| `Figure 6a` (= `Supplementary Figure 11`) | 12 | 12 | a KO background carrying the sgRNA of the gene it deleted |
| `Figure 6d` | 4 | 0 new | a KO-only or CRISPRi-on-a-KO array strain |
| `Supplementary Figure 13d` | 19 | 1 (shared) | the ΔPP_0815 background carrying one off-target sgRNA |
| `Supplementary Figure 12bd` | 2 | 1 | an uninduced plasmid-borne native operon overexpression |
| `Supplementary Figure 12ac` | 2 | 2 | the same two strains' operon Top3 abundances |

The `Figure 6a` design is the Results' own, verbatim: "We sought to investigate the
presence of off-target gene downregulation amongst our best-performing sgRNAs by comparing
isoprenol titers between pairs of knockout (KO) strains harboring either a non-target sgRNA
or the "target" sgRNA previously used to downregulate the KO gene". So the Target arm is a
record and the Non-target arm is its `phenotype_reference`, since a non-targeting sgRNA
perturbs no gene. All 12 KO backgrounds are rows of Supplementary Table 2.

### The two internal duplications, resolved by measurement

**`Supplementary Figure 13d`'s reference IS `Figure 6a`'s, so it is stored once.** The
`Non-Target` triplicate (293.9713, 298.0681, 309.4453) is bit-identical to `Figure 6a`'s
`PP_0815` / `Non-target` triplicate. The build asserts the identity and builds ONE
reference object, shared by the `Figure 6a` ΔPP_0815 record and all 19
`Supplementary Figure 13d` records. The L3 row
`off_target_non_targeting_reference_is_stored_once` re-checks it on the built store: 20
records on that background, 1 distinct reference phenotype.

**The two `Target` triplicates are NOT the same cultures, and neither is stored as the
other.** `Figure 6a` gives (422.4448, 464.3335, 495.3173) and
`Supplementary Figure 13d` gives (450.4693, 464.3335, 477.8291). Measured across all 31
sheets of the workbook: `464.3335` occurs in both sheets, and each of the other four
occurs in exactly one sheet and nowhere else. So five distinct cultures exist and the two
figures plot overlapping draws. Both captions state `n = 3`
(Fig. 6a: "...demonstrating significant off-target effects of the PP_0815 sgRNA (n = 3)";
Supplementary Fig. 13: "All strains were cultured in triplicate (n = 3)"), so

- neither triplicate is stored as the other,
- neither is dropped, which would discard four released cultures, and
- they are NOT pooled into an `n = 5` design no caption states.

Each sheet's released triplicate is its own record and carries the disagreement in its
`preprocess/source_data_panels.csv` note. The cost is stated plainly: the one shared
culture is counted twice. `Supplementary Figure 13d` is the titer arm of the panel whose
proteome is already stored, and its 20 groups pair with `Supplementary Figure 13abc`'s 20
samples, so its triplicate is the proteomed batch's; `Figure 6a`'s is the KO-comparison
panel's. That is the reading, and it does not reach the level of settling which three
cultures are "the" triplicate, which is why neither is preferred.

**The CRISPRi arms are re-exports and none is taken.** Measured, and asserted in both
directions at build time: 33 of 33 `Figure 6a` and 99 of 99 `Figure 6d` `CRISPRi` cultures
are already-stored `Figure 4b` values, and 0 of the 190 cultures of the four new arms are.
A CRISPRi culture that stopped matching means the sheets diverged; a KO culture that
started matching means a titer is about to be stored twice. Both stop the build.

**`Figure 6d`'s control triplicate is three DBTL6 control cultures.** 157.9641, 157.7208
and 156.8139 are `Figure 4b`'s `Control_P1-R1`, `Control_P3-R2` and `Control_P2-R1`, all
cycle 6. So those four records reuse the stored DBTL6 `phenotype_reference` (n = 12)
instead of storing three of its twelve members a second time.

### `PP_0812-15` and the sgRNA the sheet does not name

`PP_0812-15` is an inclusive locus-number range: "PP_0815 (subunits of a terminal oxidase
complex PP_0812-15)", corroborated by Supplementary Table 5 building `IY1449b ΔPP_0812-15`
as `PP_0813-15` deleted from `IY1449b ΔPP_0812`. Its Target arm's sgRNA is named in exactly
one place in the mirror, the Results: "While most KO strains showed similar titers to their
CRISPRi counterparts from DBTL0 (Supplementary Fig. 11), ΔPP_0815 and ΔPP_0812-15 harboring
PP_0815 sgRNA produced significantly more isoprenol compared to those with non-targeting
guides, indicating that an off-target gene was driving isoprenol production level
(Fig. 6a)." No plasmid of Supplementary Data 3 carries a `PP_0812-15` spacer and
Supplementary Data 2's only `PP_0812-15` entry is the Cpf1 `PP_0812-15_Repair` oligo, so
`KO_MULTI_GENE_GUIDE` records that sentence and a NEW multi-gene background absent from the
map stops the build rather than getting a guessed guide.

### The overexpressed operons: a transposition in the sheet, a swap in the plasmid table

The Source Data labels its second overexpression strain `pSTABL2 (PP_2971-74)`. The loci
are **PP_2791-PP_2794**, stated by five mirrored sources: the Methods ("These operons,
PP_2208- PP_2209 and PP_2791-PP_2794, were amplified along with the DBTL3 Control
Vector..."), the Results ("we overexpressed two operons, PP_2791-94 (lvaA-D; levulinic acid
degradation) and PP_2208-09 (phnW-X; phosphonoacetalaldehyde hydrolase) on secondary
plasmids"), the Supplementary Fig. 12 caption's panels c and d (both "PP_2791-94"), the
Supplementary Fig. 10 caption ("PP_2793-94 encodes proteins in the levulinate degradation
pathway"), and Supplementary Data 3's own plasmid composition. The build PROVES it from the
samples' own proteome: `assert_overexpression_operons` requires the loci a label's samples
quantify to equal the operon, and records that the label names PP_2971-PP_2974 instead.

**The two plasmid NAMES are swapped between two pinned files.** Supplementary Data 3 says
`pSTABL1` is `pRSF1010-Gm-NagR-PP_2791-94` and `pSTABL2` is `pRSF1010-Gm-NagR-PP_2208-09`;
the Source Data labels its `pSTABL1_*` samples `pSTABL1 (PP_2208-09)` and measures PP_2208
and PP_2209 in them. Both statements are kept as `provenance` and NO plasmid name is stored
on a perturbation: `GeneAdditionPerturbation.construct_name` is `None`, and what the record
carries is the operon the sample's own measured proteome names.

The extra copies are `GeneAdditionPerturbation` with `is_heterologous=False` and
`source_organism="Pseudomonas putida"`, so the runner's `host_perturbed_gene_set` keeps
them and the containment gate checks the locus. NOT
`HeterologousPathwayPerturbation`, although that is the class carrying `gene_namespace`:
these operons are not part of the isoprenol pathway, and typing them there would make the
family's `heterologous_pathway_gene_counts` rule accept 7 or 9 where it accepts 5, which is
the rule that catches a production strain that lost its pathway.

### `Phnw` / `Phnx`: the near-miss that would have swapped two measurements

`Supplementary Figure 12ac` is the only sheet of the release that puts a locus tag in
`Protein.Description`, and for its two Phn rows it puts the WRONG one.

| statement | source | says |
|---|---|---|
| `PP_2208` is `phnX`, CDS product "phosphonoacetaldehyde hydrolase" | `GCA_000007565.2` (AAN67821.1) | PP_2208 is the hydrolase |
| `PP_2209` is `phnW`, CDS product "2-aminoethylphosphonate--pyruvate transaminase" | `GCA_000007565.2` (AAN67822.1) | PP_2209 is the transaminase |
| `Phnw` = Q88KT0 = `PHNW_PSEPK` = "2-aminoethylphosphonate--pyruvate transaminase" | Source Data `Supplementary Figure 13abc` | Q88KT0 is the transaminase |
| `Phnx` = Q88KT1 = `PHNX_PSEPK` = "Phosphonoacetaldehyde hydrolase" | same | Q88KT1 is the hydrolase |
| `Phnw` -> "PP_2208", `Phnx` -> "PP_2209" | Source Data `Supplementary Figure 12ac` | the opposite |

Matching on the FUNCTION both files state puts Q88KT0 at `PP_2209` and Q88KT1 at
`PP_2208`, which is what `reconcile_locus_tags`'s symbol layer resolves and what the 19
already-stored records are keyed by. The lone outlier is that one pair of description
cells. `assert_phn_crosswalk` asserts BOTH halves, so a corrected annotation or a corrected
sheet stops the build and the decision is re-made by hand rather than silently swapping two
measurements of one operon.

### Two things measured and NOT loaded, with the reason

**The six induced levels of `Supplementary Figure 12` (12 titer groups, 12 proteome
samples).** The inducer is salicylic acid ("The vector amplicons, designed for salicylic
acid induction of the inserted genes...") and its concentrations are released as bare
numbers (0, 31.25, 62.5, 125, 250, 500, 1000) in an `Inducer concentration` column with no
unit. Measured over the mirror: `salicyl` occurs once in `paper.md` (that sentence, with no
dose), `inducer` once in `si/si1.md` (the caption's "under various inducer concentrations",
with no unit), and the dose series appears nowhere in `paper.md`, `si/si1.md`, `si/si2.md`,
`si/si3.md` or `si/si8.md`. The deferral was followed: Supplementary Data 3 refers the
NagR-pNagAa vector to Supplementary Reference 1, "Yunus, I. S. et al. Predictive
genome-wide CRISPR-mediated gene downregulation for enhanced bioproduction", mirrored as
`yunusPredictiveCRISPRmediatedGene2026`, whose Methods state an L-arabinose dose and no
salicylate dose. `ConcentrationUnit` admits no unitless member and a `Concentration` needs
a value WITH a unit, so the six levels cannot be typed; collapsing them to one
`DoseBasis.fixed` would assert that one condition yielded six different titers. At level 0
no inducer was added, so the uninduced arm needs no unit and is loaded. It is also the arm
the paper's own claim rests on: "Uninduced expression, however, showed a ~10% increase in
titer compared to the RFP control."

**`Supplementary Figure 15` (7 records, 450 values).** Its basis is the percent-of-total
Top3 column, established by elimination over the three columns
`Supplementary Figure 12ac` releases from the same pipeline: all 540 of its cells lie in
0.00037341..3.43366 with zero negatives, while `Top_3pep_counts_mean` runs 0..1.0027e8 and
`log10_%_abundance` runs -2.5027..1.1373, leaving
`%_of protein_abundance_Top3-method` (0.0031..13.7169) as the only basis whose range
contains it. The caption's three rank claims also hold on that reading: column means
PMD\* 2.480 highest, mvaE 1.214 second, mvaS 0.589 lowest of the five pathway proteins,
dCas9 0.034 ("Pathway proteins typically followed a similar rank-order trend with PMD\*
being the highest expressed followed by mvaE. MvaS was typically the lowest expression
protein in the pathway. Owing to its toxicity, expression of dCas9 was kept comparatively
low.").

That is a DIFFERENT `measurement_type` from the raw Top3 signal every record of this family
stores, and `verify_protein_dataset`'s `measurement_type_consistent` rule exists to stop
exactly that mixing. Serving it therefore needs its own dataset class and the full adapter
gate. Two further blockers: five of its six keys are the pIY670 pathway tokens, which are
not loci of the pinned assembly and so fail the runner's
`protein_and_perturbed_locus_containment_assembly`, and the sixth names the dCas9 effector,
which this release carries on `CrisprConstruct` rather than as a gene with a systematic
name (the `Cas9` key is one of the 76 already dropped for that reason). Nothing it holds is
lost silently: its 90 cultures are the per-cycle controls whose titers are already this
dataset's `phenotype_reference`, with the counts 18, 12, 12, 12, 12, 12, 12 measured and
matching `CONTROL_N`.

Under the loadable-now arithmetic of the audit the two panels were counted at 49 + 21 = 70.
The accounting closes at 39: 12 induced titer groups, 12 induced proteome samples and the 7
`Supplementary Figure 15` records are the 31 difference, each with the reason above.

### Sourced statistics for the new records

- **`n_samples` = 3, uncertainty = sample SD**, for all four titer panels. Fig. 6
  caption: "a Comparison of mean isoprenol production between strains expressing either a
  PP_0815-targeting sgRNA or a non-targeting control sgRNA in a knockout background,
  demonstrating significant off-target effects of the PP_0815 sgRNA $\left( n = 3 \right)$
  ." Supplementary Figs. 11, 12 and 13 each restate "All strains were cultured in
  triplicate $( \mathsf { n } = 3 )$ and error bars represent standard deviation." The
  loader stores the count each group actually has: 3 for every group but the
  overexpression `Control` (6 cultures, two uninduced blocks under one name) and
  `Supplementary Figure 13d`'s `PP_0378` and `PP_3416` (2 cultures each).
- **The KO backgrounds** are "Stable gene knockouts were generated from the parent strain
  IY1449b via a Cpf1-mediated repair63." Each is a row of "Supplementary Table 2: List of
  Pseudomonas putida strains constructed in this study". The JBEI part ids stay in
  `preprocess/`, not on the perturbation, so a deletion object built here is bit-identical
  to the `PP_0815` deletion the proteome family already stores.
- **The overexpression strains** are "Plasmid sequences were verified by whole plasmid
  sequencing (Primordium Labs) and ultimately transformed into IY1449b with pIY670 to
  evaluate the impact of titrated induction on isoprenol titer", so the five pathway
  perturbations stand and the extra operon copy is added on top.
- **The RFP control** is "Strains harboring genes informed by Stabl were adapted to M9
  medium and cultured for over $4 8 \mathrm { h }$ in a Biolector Pro with an RFP control
  (JBx_266188) before GC-FID analysis." Supplementary Data 3 row `pTE519` / `JBx_266188` is
  `pRSF1010-Gm-mCherry`. It is a `phenotype_reference`, which carries no genotype, so the
  mCherry marker is recorded here rather than typed.
- **The overexpression endpoint is a typed gap.** That same sentence states the endpoint as
  "over 48 h" while the shared culturing Methods state "Following $4 8 \mathrm { h }$ of
  production", so those four records carry `duration_hours=None` with a
  `ProvenanceGap(field="duration_hours")` rather than the shared 48.0. Everything else the
  sentence leaves to the shared protocol and does not contradict (M9-NREL, 24 C, the flower
  plate, the L-arabinose induction) is carried unchanged.
- **The `Supplementary Figure 13d` panel size** is Supplementary Table 1's: 14 off-target
  gene targets, 18 released samples with the repeated cultures, which is why
  "d) Isoprenol titers of off-target sgRNA strains failed to recapitulate the observed
  titer of ΔPP_0815 harboring the PP_0815 sgRNA." gives 19 records plus the one reference.

### Verification, L0 to L4, on the rebuilt dev stores

```
isoprenol_titer_carruthers2025: PASS
  [ok] L0 structural: 502 records validated
  [ok] L1 count: observed 502, expected 502
  [ok] L1 campaign_and_panel_records_partition: 465 Figure 4b campaign strains + 37 Source Data panel strains = 502
  [ok] L1 strain_count_reconciles_with_the_papers_472: 465 campaign strains + 7 with six replicates = 472 (the paper's 472)
  [ok] L2 value_fidelity: 502 values checked
  [ok] L2 uncertainty_nonnegative: 502 values checked
  [ok] L2 se_is_the_uncertainty_over_sqrt_n: 502 pairs agree within 1e-09
  [ok] L3 titer_unit_is_the_pinned_unit: stored units ['ug/mL']
  [ok] L3 uncertainty_is_typed_or_gapped
  [ok] L3 replicate_design_is_sourced_or_gapped
  [ok] L3 heterologous_pathway_gene_counts: per-record counts [5]; the dataset declares [5]
  [ok] L3 product_is_the_declared_one: stored products ['isoprenol']
  [ok] L3 off_target_non_targeting_reference_is_stored_once: 20 records on the ΔPP_0815 background share 1 distinct non-targeting reference phenotype
  [ok] L4 single_guide_titer_vs_supplementary_data_1: 120 overlapping entities agree within 0.005
  [ok] L4 ko_array_titer_vs_results_text: 2 overlapping entities agree within 1.0
  [ok] L4 panel_titers_vs_released_sheets: 37 overlapping entities agree within 1e-09
  [ok] L4 perturbed_gene_containment_assembly: 1.000 of 141 measured genes are loci of pputida_KT2440_ASM756v2
proteome_carruthers2025: PASS
  [ok] L0 structural: 21 records validated
  [ok] L1 count: observed 21, expected 21
  [ok] L1 orf_uniqueness: 26 ORFs, 8 with multiple strains (expected)
  [ok] L1 protein_key_set_sizes_are_the_panels: 21 records over key-set sizes {2: 1, 4: 1, 1424: 19}
  [ok] L2 value_fidelity: 27062 values checked
  [ok] L2 se_nonnegative: 27062 values checked
  [ok] L3 reference_finite: finite + key-matched for all 27062 values
  [ok] L3 measurement_type_consistent: single measurement_type: 'dia_nn_top3_peptide_signal_mean'
  [ok] L3 every_sample_is_a_biological_triplicate: stored replicate counts [3]
  [ok] L4 stored_target_profile_vs_released_sheet: 1424 overlapping entities agree within 1e-06
  [ok] L4 overexpression_proteome_vs_released_sheet: 6 overlapping entities agree within 1e-06
  [ok] L4 protein_and_perturbed_locus_containment_assembly: 1.000 of 1425 measured genes are loci of pputida_KT2440_ASM756v2
```

Three new rules are this revision's own. `campaign_and_panel_records_partition` asserts the
stored half of the partition the build proves on the released bytes.
`ko_array_titer_vs_results_text` joins the prose: "Combining KOs with specific sgRNAs for
PP_0528 and PP_0815 further improved titer to 4-fold that of the control $( 6 5 1 \mathrm {
m g / L } )$ and $12 \%$ more isoprenol than the two-sgRNA array in a strain without KOs $(
5 8 0 \mathrm { m g / L }$ , $p < 0 . 0 2 )$" names one NEW `Figure 6d` record and one
already-stored `Figure 4b` array, so one sentence joins the panel and the campaign at once.
Stored 651.860 against 651 and 579.534 against 580; the text prints both to integer mg/L
and is not consistent about rounding, so the tolerance is that unit.
`panel_titers_vs_released_sheets` re-reads all four panels and re-derives every stored
mean, in both directions, so a stored panel titer matching no released group fails too.

Two existing rules are now SCOPED to the campaign records, by a predicate that asks whether
a record carries a deletion or an extra native copy. `strain_count_reconciles_with_the_papers_472`
must not count KO and overexpression strains the abstract's 472 does not, and
`single_guide_titer_vs_supplementary_data_1` must not join a ΔPP_0815 strain carrying the
PP_0815 sgRNA to a DBTL0 single-guide mean: it has exactly one CRISPRi perturbation on the
same gene, so the nearest-record rule would have hidden a false join.
`every_record_carries_the_same_protein_keys` is replaced by
`protein_key_set_sizes_are_the_panels`, because `Supplementary Figure 12ac` quantifies only
the operon a sample overexpresses: the pinned multiset is 19 x 1,424 plus one 2 and one 4.

### New preprocess artifacts

- `isoprenol_titer_carruthers2025/preprocess/source_data_panels.csv` -- the 37 panel
  records with their deletions, knockdowns, native copies, reference key and note.
- `isoprenol_titer_carruthers2025/preprocess/panel_proofs.json` -- the 12 measured
  cross-sheet statements the build asserted.
- `proteome_carruthers2025/preprocess/panel_proofs.json` -- the 5 statements of the
  crosswalk, the operon correction and the uninduced pairing.
- `proteome_carruthers2025/preprocess/samples.csv` gains a `sheet` column.

### Open items for the owner, added to the five above

6. `GeneAdditionPerturbation` declares no `gene_namespace` (the field lives on
   `HeterologousPathwayPerturbation`), so a bacterial extra NATIVE copy cannot state the
   namespace of its locus tag on the leaf; it is recoverable from the record's
   `genome_reference`. Adding the field is additive but touches a class in every served
   closure.
7. `ConcentrationUnit` has no way to carry a released dose whose unit the source never
   states. Twenty-four of this release's records wait on it, and the honest alternatives
   (a unitless member, or a relative-level field on the perturbation) are both schema
   decisions, not loader ones.
8. Serving `Supplementary Figure 15` needs its own `ProteinAbundance` dataset class for the
   percent-of-total basis, plus a containment rule that admits a protein key the record's
   own genotype declares heterologous. The mirror image of the de Siqueira finding (rank 5
   of the audit), so one decision unblocks both.
9. **Rank 8 of the audit, the knockdown ratios, is still CONDITIONAL and nothing here
   changes that.** This branch did not touch it. Working view, unverified by any code
   written here: the contradiction is real, since `ProteinAbundancePhenotype`'s docstring
   forbids a ratio while the Yunus loader stores one, and `Figure 3c` must be the authority
   over Supplementary Data 1 because the audit measured Supplementary Data 1's two
   expression headers to be swapped. The ratio question is the same one as item 8's: both
   want a protein phenotype whose value is not an absolute.

## 2026.10.09 - The Dryad campaign proteome, consumed: a third family paired to the 465 titer records

Issue #739. The Dryad deposit `10.5061/dryad.gtht76hzh` (`v20250820`) was retrieved by
hand on 2026-10-09 (`datadryad.org` serves an Anubis JavaScript proof-of-work to
scripts) and deposited under
`$DATA_ROOT/torchcell-raw/carruthersAutomationMachineLearning2025/data/dryad/` with a
`DEPOSIT.md` recipe and a `SHA256SUMS.txt`. All four files are now in the raw-mirror
manifest as `RetrievalMethod.manual_browser` records carrying that recipe verbatim: the
arrival zip (the bytes that arrived) plus the three members a loader reads.

### What one number is, sourced from the deposit's own README

| sourced value | quote (verbatim, Dryad README, "Files and variables") |
|---|---|
| `CAMPAIGN_TOP3` | "All other table values: (float): Percentage of the proteome for the specific protein as calculated by the Top3 peptide absolute protein quantification method as detailed in Ahrne et al. 2013 (DOI:10.1002/pmic.201300135), consisting of the average signal response of the three most intense tryptic peptides for each protein. When the protein is not detected or is detected with fewer than three peptides the field is left blank (nan)." |
| `CAMPAIGN_BLANK_IS_ABSENT` | "When the protein is not detected or is detected with fewer than three peptides the field is left blank (nan)." |
| `CAMPAIGN_ACCESSION_KEYS` | "All other column headers: Uniprot accession IDs" |
| `CAMPAIGN_TITER_IN_MG_PER_L` | "The file also contains the isoprenol titer measured in mg/L for each line." |
| `CAMPAIGN_LINE_COLUMN_RULE` | "Line: (str) The line name with the replicate ID removed" |
| `CAMPAIGN_GENE_LIST_IS_THE_LINE` | "Genes_targeted_for_CRISPRi:(str)A list of genes targeted for CRISPR interference (CRISPRi) for each line in the experiment." |

A stored abundance is therefore the mean, over a strain-cycle's cultures, of the released
per-replicate PERCENT of the proteome, and its `measurement_type` is
`dia_nn_top3_percent_of_proteome_mean`. The panel family's
`dia_nn_top3_peptide_signal_mean` is the raw Top3 signal of a different sheet on a
different background, so the two are never pooled.

Two of those README sentences are MEASURED DEVIATIONS from the bytes, recorded rather
than followed:

- `Line` is not `Line_name` minus the replicate id in DBTL6: all 189 DBTL6 rows (177
  non-control, 12 control) carry a `PRT1093_` prefix their `Line_name` does not.
  `PRT1093` appears in no mirrored byte of this paper, so the strain key is derived from
  `Line_name` and the prefix is recorded, never typed as a perturbation.
- `Genes_targeted_for_CRISPRi` is not a gene list but the `Line` cell verbatim, in 1,419
  of 1,497 rows, and blank in the other 78, all of them DBTL0-5 controls. Nothing is read
  from it; it is asserted against `Line`.

### Measured shape of the deposit (all 2026-10-09, on the pinned sha256)

| quantity | measured |
|---|---|
| released cultures | 1,497 |
| accession columns | 2,187 |
| non-control `(construct, DBTL cycle)` strain-cycles | 465 |
| cultures per strain-cycle | 3 for 461, 6 for 4 |
| per-cycle control cultures | 18, 12, 12, 12, 12, 12, 12 (DBTL0 to DBTL6) |
| blank cells | 823,818 of 3,273,939 |
| released zero cells | 23,750 |
| per-culture row sum over all accessions | 99.9096 to 100.0128 |
| accessions reaching exactly one KT2440 locus | 1,842 (0.842250) |
| accessions reaching several | 1 (`Q877U6`, `PP_1157` and `PP_3365`) |
| accessions reaching none | 344 |
| record key-set sizes | 1,147 to 1,688, median 1,443 |
| stored per-record percentage sums | 28.705 to 92.951 |
| dropped-accession share of the proteome | 0.171949 mean, 0.763987 worst |

The 465 strain-cycles are exactly the 465 `(construct, cycle)` identities the titer
family stores, so **every one of the 465 titer records gains a paired feature row**. The
nine Source Data cultures with no proteome row are R4-R6 of `PP_0814_PP_4192`,
`PP_0814_PP_4862` and `PP_2137_PP_4189` in DBTL1; all three strain-cycles still have a
record, from their R1-R3.

The worst culture is `PP_1506_PP_4120-R3` (DBTL6): 63.11983% of its released proteome is
porcine trypsin (`P00761`), which carries no KT2440 locus tag, leaving 23.603774% stored.
That is why this family carries a percentage CEILING (100.05) and deliberately no floor:
a floor would assert a contamination level rather than a unit.

### The UniProt accession crosswalk, and why it is a new reader

The deposited matrix is keyed by UniProt ACCESSION while `ProteinAbundancePhenotype` keys
by locus tag, and `reconcile_locus_tags` resolves NAMES, not accessions. The crosswalk
added in `torchcell/datasets/bacteria_common.py` (`uniprot_locus_crosswalk`,
`resolve_uniprot_accessions`) reads the one mirrored file that states the relation: the
assembly set's own GOA proteome file, column 2 the accession and column 11 its locus
tags. For `pputida_KT2440_ASM756v2` that is `109.P_putida_KT2440.goa`, sha256
`575731316d9fcb98580dd7e2209a0239c909ada389e42c4052e5a8f7a1069a81`, 25,276 annotation
rows, 3,877 accessions with one `PP_` tag and 10 with two. No new artifact and no network
call: it is the same pinned member the KT2440 genome already reads its GO from.

A second route exists for the accessions the Source Data's own panel sheet also carries,
through its `Protein` gene key. Of the 1,224 accessions both files key, 1,222 reach the
same locus by both routes. The two that do not are pinned by accession and by both loci
in `CAMPAIGN_CROSSWALK_DISAGREEMENTS`, because each is a SYMBOL collision on the sheet's
route, not a GOA defect:

| accession | GOA route | sheet route | why |
|---|---|---|---|
| `Q88G93` | `PP_3832` | `PP_4472` | GOA states the accession's own tag; the symbol `csrA` reaches another locus of this assembly |
| `Q88L01` | `PP_2137` | `PP_2051` | same, for `fadA` |

Correction to an earlier draft of this work: that comparison was first written up as
1,225 shared accessions with three disagreements, and it was pinned under a 1% tolerance.
Both were wrong. The measurement is 1,224 shared and two disagreements, and the gate is
now an exact set: a third disagreement is a new fact about one of the two files, not an
accepted error rate.

### The reference, and why it is projected

The per-cycle controls are the `phenotype_reference`, not records, as in the titer family.
Each record's reference is its cycle's control profile PROJECTED onto that record's own
key set, which the shared protein gate requires (`L3 reference_finite` asserts experiment
and reference are key-matched so a per-protein ratio is defined everywhere). The
projection discards nothing: every one of the 465 records' key sets is a SUBSET of its
cycle control's, 0 records with a key the control lacks and 0 of 658,405 record-keys lost.

### L0-L4 on the built dev store

`python -m torchcell.database.build_dataset_lmdb --dataset CampaignProteomeCarruthers2025Dataset --retire-existing`
built 465 records in 31 s, gene_set 126, at
`$DATA_ROOT/data/torchcell/campaign_proteome_carruthers2025`.

| level | rule | result |
|---|---|---|
| L0 | structural | 465 records validated |
| L1 | count | observed 465, expected 465 |
| L1 | orf_uniqueness | 126 ORFs, 62 with multiple strains |
| L1 | campaign_genotypes_are_the_titer_familys | 465 records over 401 distinct CRISPRi target sets; the titer family's 465 strain-cycles give 401 |
| L2 | value_fidelity | 658,405 values checked |
| L2 | se_nonnegative | 657,354 values checked |
| L3 | reference_finite | reference abundance finite and key-matched for all 658,405 values |
| L3 | measurement_type_consistent | single `dia_nn_top3_percent_of_proteome_mean` |
| L3 | stored_abundances_are_percent_of_proteome | 28.705 to 92.951 over 465 records, under the 100.05 ceiling |
| L4 | stored_campaign_profile_vs_deposited_matrix | 1,616 overlapping entities agree within 1e-09 |
| L4 | protein_and_perturbed_locus_containment_assembly | 1.000 of 1,871 measured genes are loci of `pputida_KT2440_ASM756v2` |

The other two families were rebuilt on the same closure: 502 titer records (465 campaign
strain-cycles plus the four panels' 37) and 21 panel-proteome records, both passing their
own batteries. The two pinned numbers in the `@pytest.mark.data` accounting tests were
stale from the 2026.10.08 panel work and are corrected to the measured 514 candidate / 502
kept / 12 dropped and 21 kept / 12 dropped.

### Open decisions

- `PRT1093` (the DBTL6 `Line` prefix) is recorded and not typed. No mirrored byte of this
  paper defines it, so it cannot become a perturbation or a strain identifier.
- `Q877U6` carries both `PP_1157` and `PP_3365` in the GOA file, so one abundance column
  stands for two genes. It is dropped rather than keyed to either, and listed in
  `preprocess/dropped_accessions.csv`.
- The 344 accessions with no locus tag are the heterologous pathway proteins, the dCas9
  effector, resistance markers and proteomic contaminants the DIA-NN search database was
  built to include, plus host proteins UniProt-GOA carries no tag for. None has a gene
  node to key an abundance to.

## 2026.10.09 - The fourth family: the released differential proteomics (issue #770)

Numbered fourth after the campaign proteome landed above, so this release now serves a
titer, an absolute panel proteome, the Dryad campaign proteome and this contrast.

`ProteomeFoldChangeCarruthers2025Dataset` serves the per-protein log2 fold changes this
release ships and the three earlier classes had no field for. It is a
`BacterialProteinFoldChangeExperiment` dataset, not a mode of
`ProteomeCarruthers2025Dataset`: that class's number is an absolute Top3 level, this one's
is a ratio against a named denominator, and only the relative class has a per-protein
p-value. Open item 9 above asked for "a protein phenotype whose value is not an absolute";
`ProteinFoldChangePhenotype` is that, and this is its first P. putida consumer.

Dev store: `$DATA_ROOT/data/torchcell/proteome_fold_change_carruthers2025`, built by
`python -m torchcell.database.build_dataset_lmdb --dataset
ProteomeFoldChangeCarruthers2025Dataset --retire-existing`.

### 16 records, and what each one is

| sheet | records | genotype | reference_basis |
|---|---|---|---|
| `Figure 5b` | 14 | pIY670 pathway + one CRISPRi leaf | the non-target control strain |
| `Figure 6b` | 2 | pIY670 pathway + a deletion AND the CRISPRi leaf of the SAME locus | a non-targeting control sgRNA in a knockout background |

5,958 fold changes in all: 5,732 from `Figure 5b` and 226 from `Figure 6b` (14 for
`PP_0812`, 212 for `PP_0815`). Every record carries the matching p-value and
`n_replicates = 3` per protein, `fold_change_scale = log2`, and
`measurement_type = dia_log2_fold_change_paired_two_tailed_t_test`.

The reference phenotype is `ProteinFoldChangePhenotype.neutral_reference()`, which is 0.0
on the log2 scale for every stored key. That is not a measurement and nothing is imputed:
a fold change's denominator IS its scale's neutral value, so experiment over reference
reproduces the released number exactly.

### Every sourced value, quoted verbatim with its pin

All quotes below are verbatim substrings of mirrored bytes and are asserted to be so.

- `paper.md`, sha256 `ca9a8a2593d2ae3ab3bacfb767e797ece2bdaa0228a4f798f1c38e1af73ef88d`:
  - Fig. 5 caption (the SCALE and the TEST): "b Statistically significant
    Log2(Fold-change) values (paired two-tailed Student’s $T -$ test, $p { < } 0 . 0 5 )$
    for selected sgRNAs of electron transport chain complexes and selected proteins from
    the TCA cycle. POI $\mathsf { L o g } _ { 2 } \mathsf { F C }$ cells are bolded.
    Source data are provided in the Source Data file."
  - Fig. 6 caption (the two KO contrasts): "b Volcano plots of two KO strains,
    ΔPP_0812 and ΔPP_0815, showing fold-change differences in global protein
    expression with a target vs. non-target sgRNA."
  - Fig. 6a caption (the KO DENOMINATOR): "a Comparison of mean isoprenol production
    between strains expressing either a PP_0815-targeting sgRNA or a non-targeting
    control sgRNA in a knockout background, demonstrating significant off-target effects
    of the PP_0815 sgRNA $\left( n = 3 \right)$ ."
  - Methods, Statistics and reproducibility (the TEST again, and the REPLICATES): "Where
    applicable, statistical significance was determined using a paired Student’s T-test,
    where $p { < } 0 . 0 5$ ." and "All strains were cultured as biological triplicates
    $\left( n = 3 \right)$ ."
  - Results (the nearest statement about a THIRD `Figure 6b` column, and the reason it is
    not taken): "Furthermore, both deletion strains displayed broad changes in the
    proteome that were not reflected in other cytochrome ${ \mathsf { b o } } _ { 3 }$
    subunit deletions when comparing non-target and target sgRNAs (e.g., ΔPP_0812)
    (Fig. 6b)."
- `si/si1.md`, sha256 `2f83cfecc539e6607e33c51c420fb0be95c335a494cba6ef485eb5cb627ea0a5`:
  - Supplementary Information contents (the single-guide DENOMINATOR): "Supplementary
    Figure 9: Heatmaps of relevant pathways among best performing sgRNAs compared to the
    non-target control strain"
  - Supplementary Figure 10 caption (what the refused sheet says about itself): "Depicts
    the protein levels that were significantly changed (paired two-tailed Student’s
    T-test, $\mathsf { p } < 0 . 0 5$ ) across 25 of the best performing sgRNA
    combinations."
- `si/si9.xlsx` (raw mirror `41467_2025_66304_MOESM9_ESM.xlsx`), sha256
  `1b3a7ab5f165386ba1c11e8873c397e7b03f5189274c0a423c5c60dd3616c1c7`: the
  `Supplementary Figure 9` sheet's one cell, "See Figure 5b", and the header cell
  `PP_0368_log10_pval`.

The `See Figure 5b` cell is the load-bearing measurement. Without it, the Supplementary
Fig. 9 caption would be a statement about some other figure, and `Figure 5b` would have no
sourced denominator at all. `assert_fold_change_pointer` reads that sheet on every build
and refuses any other content, so the sourced `reference_basis` cannot silently detach
from its evidence. Every quote above is stored as a module constant whose text is asserted
to be a substring of the mirrored file, so a drifted OCR cannot leave a stale quote behind.

### The p-value is converted, not estimated

The released column is unsigned -log10(p). Measured over all 6,222 released cells of the
two sheets: the range is 1.30103425637741 to 19.3125325679514 with no negative value, so
both sheets are pre-filtered at the caption's p<0.05 (the largest recovered probability is
0.04999950946964488, the smallest 4.869310086069108e-20). `p_value_from_neg_log10` applies
`p = 10**-x`, asserts the round trip `-log10(p) == x` within 1e-12 and refuses anything at
or above 0.05. Measured maximum round-trip error over all 6,222 values: exactly 0.0.

### Key reconciliation

`reconcile_locus_tags` runs once over the UNION of both sheets' row keys against
`pputida_KT2440_ASM756v2`: 1,395 of 1,414 resolve (0.9866), and `MIN_RESOLVED_FRACTION` is
0.98. Per sheet it is 1,284 of 1,290 (`Figure 5b`) and 358 of 372 (`Figure 6b`). The 19
that do not resolve are ledgered in `preprocess/dropped_protein_keys.csv` and are dropped
from every record's map, because a key that is no locus of the pinned assembly has no gene
node to key a ratio to: twelve `A0A140F*` UniProt accessions, `Q9FD70`, `EF_1364`,
`MM_1762`, `SPy_1046`, `YNR043W`, `b4055 JW4015`, and the one two-tag key
`PP_1157 PP_3365`. No stored key collides: zero released keys reconcile to a shared locus.

`Figure 6b` also carries 181 rows that hold a `primary_name` with no `Locus Name` and no
value. They are skipped, and a keyless row that ever carries a value stops the build.

### The `Figure 6b` decision: 2 of 10 columns, and why

The sheet releases ten contrast columns. The Fig. 6 caption names a contrast for exactly
two of them ("two KO strains, ΔPP_0812 and ΔPP_0815 ... with a target vs. non-target
sgRNA"), so those two are built and the other eight are ledgered unbuilt with the
measurement that refused each, in `KO_FOLD_CHANGE_UNSOURCED_REASONS` and in
`preprocess/build_accounting.json`. Measured on the pinned workbook:

| column | measurement | refused because |
|---|---|---|
| `Control` | also the name of the campaign's non-targeting control line in `Figure 4b` | the header cannot be read as a strain designation without choosing between a control strain and a contrast against one |
| `PP_0368`, `PP_0751`, `PP_0813`, `PP_0814` | each IS a `Figure 6a` KO-background label | no mirrored statement names any of them as a `Figure 6b` contrast |
| `PP_0812_15` | a `Figure 6a` KO-background label (`PP_0812-15` there) | the nearest statement is the Results' "both deletion strains", a pronoun whose antecedent would have to be resolved against a caption that says "two KO strains" and names which two |
| `PP_0751_PP_0812` | a BUILT two-sgRNA CRISPRi array: present as a `Figure 4b` line name and in Supplementary Table 4's DBTL1-6 array list | not a KO background at all, so the denominator could be the non-targeting control or a KO carrying one, and the release states neither |
| `PP_1317_PP_0812` | absent from `Figure 4b`'s line names, from `Figure 6a`'s KO-background labels AND from Supplementary Table 4 | matches no released strain, so neither the numerator strain nor the denominator can be sourced |

`PP_0812_15` is the nearest miss and is called out deliberately: it is a real KO
background and the Results sentence plausibly covers it, but taking it would mean
inferring a contrast, which is what this loader refuses to do.

### `Supplementary Figure 10` is refused entirely, with its measurement

26 keys x 25 strain columns = 650 values, no empty cell, no `_log10_pval` column anywhere
in the header, values signed from -7.05757655263963 to 3.92161053900316 with median
-1.0118185429312652, and only 2 of the 26 keys a `PP_` locus tag (`PP_2793`, `PP_2794`);
the other 24 are title-cased protein symbols (`AcsA1`, `CyoA`, `ValS`, and the released
sheet's own inconsistent `Ilvl` and `RPsJ`).

The blocker is a required field with no source. `fold_change_scale` is required, and no
mirrored statement names a scale or a unit for this sheet: its caption says only
"Heatmap of significantly changed proteins present in all 25 best performing CRISPRi
strain" and, in the body, that the values are "protein levels that were significantly
changed". A log2 reading is consistent with the signed range but is a HYPOTHESIS the
release does not state, and storing it would assert a scale the source never gave.
`assert_best_array_heatmap_refusal` re-measures the sheet on every build and stops the
build if it gains a p-value column or stops being dense, so the recorded refusal can never
go stale silently.

### Retention arithmetic

49 candidates = 14 `Figure 5b` columns + 10 `Figure 6b` columns + 25
`Supplementary Figure 10` columns. 16 kept, 33 dropped = 8 unsourced `Figure 6b` columns +
25 refused heatmap columns. `control_rows` is 0: this release publishes the ratio, never
the denominator's own numbers.

### L0-L4, measured on the built store

`python -c "from torchcell.verification.runners import
run_bacterial_protein_fold_change; run_bacterial_protein_fold_change('$DATA_ROOT')"`
-> PASS.

| level | row | verdict | detail |
|---|---|---|---|
| L0 | `structural` | pass | 16 records validated against `ExperimentType` |
| L1 | `count` | pass | observed 16, expected 16 |
| L1 | `contrast_uniqueness` | pass | 16 distinct `(genotype, environment, reference_basis)` contrasts, one record each |
| L1 | `fold_change_contrast_coverage` | pass | 14 `Figure 5b` contrasts and `Figure 6b` contrasts `['PP_0812', 'PP_0815']` |
| L2 | `value_fidelity` | pass | 5,958 fold changes, all finite |
| L2 | `p_values_are_probabilities` | pass | all 5,958 p-values lie in (0, 1] |
| L3 | `reference_is_the_scales_neutral_value` | pass | all 5,958 reference values are 0.0 and key-matched to the experiment |
| L3 | `fold_change_scale_consistent` | pass | single scale `log2` |
| L3 | `measurement_type_consistent` | pass | single `dia_log2_fold_change_paired_two_tailed_t_test` |
| L3 | `fold_change_biological_triplicate` | pass | replicate counts `[3]` |
| L4 | `stored_fold_changes_vs_released_sheets` | pass | 5,958 entities agree within 0.0, re-read from the raw mirror |
| L4 | `stored_p_values_invert_to_released_neg_log10` | pass | 5,958 entities agree within 1e-12 |
| L4 | `protein_and_perturbed_locus_containment_assembly` | pass | 1.000 of 1,335 measured genes are loci of `pputida_KT2440_ASM756v2` |

The two cross-source rows re-read `si/si9.xlsx` from the raw mirror and reconcile its keys
again, so a store that drifted from its source is caught per protein rather than in
aggregate. The L4 containment row comes from the family runner, which checks the union of
the tested proteins and the perturbed host genes.

### Files

- loader: the third class in `torchcell/datasets/pputida/carruthers2025.py`, with its
  readers (`read_fold_change_rows`, `fold_change_contrasts`, `read_best_array_heatmap`),
  its conversion (`p_value_from_neg_log10`), its three build-time assertions
  (`assert_fold_change_pointer`,
  `assert_fold_change_contrasts_are_released_strains`,
  `assert_best_array_heatmap_refusal`) and its report (`fold_change_report`).
  `verify_build`'s `family` literal gains `"fold_change"`.
- family gate: `torchcell/verification/protein_fold_change.py`
  (`verify_protein_fold_change_dataset`, `protein_fold_change_locus_set`,
  `fold_change_p_value_round_trip`). `_contrast` keys on genotype AND environment AND
  denominator, so a wild-type panel that varies only the environment is not collapsed to
  one contrast.
- runner: `BACTERIAL_PROTEIN_FOLD_CHANGE_DATASETS` +
  `run_bacterial_protein_fold_change` in `torchcell/verification/runners.py`, wired into
  `run_all`.
- adapter: `torchcell/adapters/carruthers2025_proteome_fold_change_adapter.py` and
  `torchcell/adapters/conf/proteome_fold_change_carruthers2025_adapter.yaml`, which enable
  `protein fold change phenotype (chunked)` and
  `protein fold change phenotype reference` in place of the protein-abundance pair.
- tests: `tests/torchcell/datasets/pputida/test_carruthers2025_fold_change.py` (47) and
  `tests/torchcell/adapters/test_carruthers2025_proteome_fold_change_adapter.py` (5). The
  synthetic Source Data workbook in `tests/torchcell/datasets/pputida/test_carruthers2025.py`
  grew the four fold-change sheets so `main()` is covered over all three families.

### Open items for the owner, added to the nine above

10. The release publishes no standard error for a fold change, so
    `protein_fold_change_se` is `None` on every record. It is not a `ProvenanceGap`
    (the field is optional and the phenotype's `label_statistic_name` already names it),
    but a consumer that wants a weight per protein has only the p-value and n = 3.
11. Eight of `Figure 6b`'s ten columns are released data this ontology cannot hold, for
    want of one sentence naming each column's denominator. The honest options are to
    leave them out (what this branch does) or to add a typed "contrast whose reference
    strain is unstated" axis, which is a schema decision.
12. `Supplementary Figure 10`'s 650 values wait on a mirrored statement of their scale.
    If one is found, the sheet becomes 25 more records with no other change, since its
    strain columns are array names this release already types.

## 2026.10.11 - The isoprenol product docstring follows the existing row (#726)

`isoprenol_product`'s docstring still described a typed gap and a row "raised in the PR";
the row exists (PubChem CID 12988, `CPJRRXSHAYUTGL-UHFFFAOYSA-N`, since PR #729) and the
stores already carry it, so only the text changed. The stores were not rebuilt; the titer
and proteome stores were re-verified at this branch by slurm array 3882.

### L0-L4 at this branch

#### `IsoprenolTiterCarruthers2025Dataset`

502 records; store built 2026-10-10 09:15 UTC; 1 report(s); verdict **PASS**.

Report `verification_report.json` (written 2026-10-11 08:32 UTC):

| level | rule | result | message |
|---|---|---|---|
| L0 | `structural` | pass | 502 records validated |
| L1 | `count` | pass | observed 502, expected 502 |
| L2 | `value_fidelity` | pass | 502 values checked |
| L2 | `uncertainty_nonnegative` | pass | 502 values checked |
| L2 | `se_is_the_uncertainty_over_sqrt_n` | pass | 502 pairs agree within 1e-09 (titer_se == titer_uncertainty / sqrt(n_samples)); 0 records release no uncertainty and store no titer_se |
| L3 | `titer_unit_is_the_pinned_unit` | pass | stored units ['ug/mL']; Supplementary Data 1 and the Source Data release mg/L and ConcentrationUnit has no mg/L member; 1 mg/L == 1 ug/mL exactly, so the released number is stored verbatim under the numerically identical unit |
| L3 | `uncertainty_is_typed_or_gapped` | pass | an uncertainty number and its type are both stored, or both named in provenance_gaps; a number without its type is unreadable |
| L3 | `replicate_design_is_sourced_or_gapped` | pass | a replicate count and what one replicate IS are both stored, or both named in provenance_gaps |
| L3 | `heterologous_pathway_gene_counts` | pass | per-record heterologous pathway gene counts [5]; the dataset declares [5] |
| L3 | `product_is_the_declared_one` | pass | stored products ['isoprenol']; the dataset titers ['isoprenol'] |
| L1 | `campaign_and_panel_records_partition` | pass | 465 Figure 4b campaign strains + 37 Source Data panel strains = 502 |
| L1 | `strain_count_reconciles_with_the_papers_472` | pass | 465 campaign strains + 7 with six replicates = 472 (the paper's 472) |
| L3 | `off_target_non_targeting_reference_is_stored_once` | pass | 20 records on the ΔPP_0815 background share 1 distinct non-targeting reference phenotype(s); Figure 6a and Supplementary Figure 13d export that triplicate identically, so there must be exactly one |
| L4 | `single_guide_titer_vs_supplementary_data_1` | pass | 120 overlapping entities agree within 0.005 |
| L4 | `ko_array_titer_vs_results_text` | pass | 2 overlapping entities agree within 1.0 |
| L4 | `panel_titers_vs_released_sheets` | pass | 37 overlapping entities agree within 1e-09 |
| L4 | `perturbed_gene_containment_assembly` | pass | 1.000 of 141 measured genes are loci of pputida_KT2440_ASM756v2 (>= 1.0) |

#### `ProteomeCarruthers2025Dataset`

21 records; store built 2026-10-10 09:16 UTC; 1 report(s); verdict **PASS**.

Report `verification_report.json` (written 2026-10-11 08:32 UTC):

| level | rule | result | message |
|---|---|---|---|
| L0 | `structural` | pass | 21 records validated |
| L1 | `count` | pass | observed 21, expected 21 |
| L1 | `orf_uniqueness` | pass | 26 ORFs, 8 with multiple strains (expected) |
| L2 | `value_fidelity` | pass | 27062 values checked |
| L2 | `se_nonnegative` | pass | 27062 values checked |
| L3 | `reference_finite` | pass | reference abundance finite + key-matched for all 27062 values |
| L3 | `measurement_type_consistent` | pass | single measurement_type: 'dia_nn_top3_peptide_signal_mean' |
| L1 | `protein_key_set_sizes_are_the_panels` | pass | 21 records over key-set sizes {2: 1, 4: 1, 1424: 19} |
| L3 | `every_sample_is_a_biological_triplicate` | pass | stored replicate counts [3]; Supplementary Fig. 13: 'All strains were cultured in triplicate (n = 3)' |
| L4 | `stored_target_profile_vs_released_sheet` | pass | 1424 overlapping entities agree within 1e-06 |
| L4 | `overexpression_proteome_vs_released_sheet` | pass | 6 overlapping entities agree within 1e-06 |
| L4 | `protein_and_perturbed_locus_containment_assembly` | pass | 1.000 of 1425 measured genes are loci of pputida_KT2440_ASM756v2 (>= 1.0) |

## 2026.11.17 - One record per released culture

The owner ruled that replicate measurements a source releases individually are stored one
record per replicate, never collapsed to a mean plus a SD: the data is the data, and
principle 2 of [[database.constitution]] forbids collapsing a released record. Mean and SD
are a modeling-time derivation. Three of the four families of this release were storing
group means, so all three change; the fold-change family does not, because the source
releases only contrasts.

### Before and after

| family | record unit before | before | record unit after | after |
|---|---|---|---|---|
| `IsoprenolTiterCarruthers2025Dataset` | `(construct, DBTL cycle)` strain, mean + sample SD | 502 | one released culture | 1,525 |
| `ProteomeCarruthers2025Dataset` | released sample, mean + SE over 3 replicates | 21 | one released `(sample, replicate)` | 63 |
| `CampaignProteomeCarruthers2025Dataset` | `(construct, DBTL cycle)` strain-cycle, mean + SE | 465 | one released culture of the Dryad matrix | 1,407 |
| `ProteomeFoldChangeCarruthers2025Dataset` | released contrast column | 16 | unchanged, the release is a contrast | 16 |

The titer total decomposes as 1,416 `Figure 4b` campaign cultures (465 strain-cycles: 458
triplicates and 7 six-culture strains) plus 109 panel cultures: 36 from `Figure 6a`
(12 KO backgrounds x 3 Target cultures), 12 from `Figure 6d` (2 KO-only and 2
CRISPRi-on-a-KO lines x 3), 55 from `Supplementary Figure 13d` (3 Target plus 52
off-target cultures) and 6 from `Supplementary Figure 12bd` (2 uninduced overexpression
strains x 3). The 63-record proteome total is 19 samples x 3 plus 2 overexpression samples
x 3.

### What a record carries now

`titer` / `protein_abundance` is the released cell verbatim; `n_samples` is 1 and
`sample_unit` is `biological_replicate`; `n_replicates` is 1 per protein key;
`titer_uncertainty`, `titer_uncertainty_type`, `protein_abundance_se` are `None` beside a
typed `ProvenanceGap` whose note says why (one measurement has no dispersion of its own);
and `replicate_id` is the source's own label for that culture. A blank proteome cell is
absent from that record's map, now per replicate rather than per sample.

`phenotype_reference` is unchanged in kind: the per-cycle or per-panel control group's
mean with its sample SD and its n, and `replicate_id=None`, which is what makes it a
labeled aggregate summary rather than a measurement.

### Where each `replicate_id` comes from, per subset

| subset | `replicate_id` | why |
|---|---|---|
| `Figure 4b` | the `Line Name` cell, e.g. `PP_0815_PP_1317-R1` | the sheet's own label |
| `Figure 6d`, `Supplementary Figure 12bd`, `Supplementary Figure 13d`, both proteome sheets | the released line, strain or sample label joined to the `Replicate` cell, e.g. `PP_0812-15_KO with PP_0815/R1` | the replicate cell alone does not identify a culture: one genotype is released by two sheets (`Figure 6a`'s `PP_0812-15` Target arm and `Figure 6d`'s `PP_0812-15_KO with PP_0815` line) and one genotype is released as three independent cultures (`PP_0977_1`, `PP_0977_2`, `PP_0977_3`) |
| `Figure 6a` | `<background>/<arm> row <n>` | that sheet prints no replicate column at all |
| the Dryad matrix | its own `Line_name` | the deposit's own label |

What no label can carry is the DBTL cycle: `ProductTiterPhenotype` has no field for it and
63 constructs were screened in more than one cycle, so those cultures share a
`(genotype, replicate_id)` key and are told apart only by their values. The count is
pinned in `TITER_DUPLICATED_REPLICATE_KEYS` so a NEW collision fails the gate, and the
cycle-aware checks run at build time where the cycle column is in hand. A field for the
campaign round is the honest fix and is raised in the PR rather than taken here.

### The decision NOT taken: control cultures are still not records

Every released control culture stays the `phenotype_reference` it was: the 90 campaign
controls (18 in DBTL0, 12 per later cycle), the 36 `Figure 6a` Non-target cultures, the 6
overexpression Control cultures and the 3 `Figure 6d` Control cultures (which are three of
the twelve stored DBTL6 controls anyway). The reason is a schema limit, not a preference,
and it is recorded in `CONTROL_AS_RECORD`:

- a control strain is the production strain carrying the dCas9 vector with a NON-TARGETING
  sgRNA, and the overexpression control carries the RFP vector `pRSF1010-Gm-mCherry`;
- every `GenePerturbation` leaf requires a gene, and `Genotype` holds nothing but
  perturbations, so a present plasmid that perturbs no gene has nowhere to go;
- storing such a culture with the five pIY670 pathway perturbations alone would assert
  IY1452b WITHOUT the vector that makes it a control, which principle 4 of
  [[database.constitution]] forbids: "A perturbation is an edit to the total genomic
  content of the cell: deletions, integrations, alleles, present plasmids, heterologous
  cassettes.";
- the two sibling CRISPRi releases do the same: Yunus 2026's nontarget control and Lim
  2025's IPL400 arm are denominators, not records.

Admitting them needs a schema decision (a construct-only perturbation leaf, or a
`Genotype`-level present-plasmid field), which is owned elsewhere.

### The measurement_type strings are correct and stay as they are

`dia_nn_top3_peptide_signal_mean` and `dia_nn_top3_percent_of_proteome_mean` both keep the
word `mean`, because the mean they name is over PEPTIDES, not over replicates. The Methods
define it: "The Top3 method, which is the average MS signal response of the three most
intense tryptic peptides of each identified protein", and the Dryad README repeats it for
the percent column: "Percentage of the proteome for the specific protein as calculated by
the Top3 peptide absolute protein quantification method as detailed in Ahrne et al. 2013
(DOI:10.1002/pmic.201300135), consisting of the average signal response of the three most
intense tryptic peptides for each protein." Measured on the pinned bytes, no replicate
averaging can be in
a released cell either: the panel sheet carries one cell per `(sample, protein, replicate)`
(60 blocks of 1,503 rows) and the Dryad matrix one row per culture (1,497 rows). The
`SourcedValue` notes on `TOP3` and `CAMPAIGN_TOP3` now say that, where they used to say the
stored number was a mean over replicates.

### The fold-change replicate count is now sourced from a proteomics statement

`n_replicates` on a `Figure 5b` / `Figure 6b` record was 3 sourced from the TITER
triplicate sentence in Methods "Statistics & reproducibility". The right statement is the
authors' own reply to Reviewer 2 in the peer-review file (`si/si2.md`, sha256
`5961601d89aece72e1f47e39dc1936e00d1fad029653cdbead4db671c5a3b505`), verbatim: "Our
proteomics data set has a single measurement for each replicate at $\tan = 4 8$ hours." One
proteomics measurement per replicate culture, over the cultures of "All strains were
cultured as biological triplicates $\left( n = 3 \right)$ ." (restated in the Reporting
Summary as "All strains were cultured in triplicate."), makes the paired two-tailed
t-test's n the three cultures. The new `FOLD_CHANGE_N_REPLICATES` carries the si2 quote and
names the other two in its note; `si2.md` joins the module's pinned mirror files for it.
Neither caption prints an n for the contrast, which is why the value needed a chain rather
than one sentence.

### The pass-filter column: the paper's statements and the owner's, separately

The boolean `pass filter?` column is released PER CULTURE in `Figure 4b` and is carried in
`preprocess/pass_filter.csv`, now keyed by `(construct, cycle, replicate_id)`. Measured on
the pinned workbook it is constant within every strain-cycle group (0 of 465 groups
disagree), and its distribution over the 1,506 released rows is 774 fail / 642 pass among
the strains and 78 pass / 12 fail among the controls. It is NOT on the record; a modeler
joins it from that file.

What it reports has two statements, and they are kept apart:

**(a) What the mirrored paper says.** Results: "Guides were filtered out from our training
set if they (1) had insufficient downregulation compared to the control (e.g., PP_1023),
(2) downregulated the POI nonspecifically in many other strains (e.g., PP_0582), or (3)
resulted in isoprenol titers below $6 6 . 6 \mathrm { m g / L }$ (Fig. 3b)." Methods, DBTL0:
"(1) below $90 \%$ of the library mean for the target; (2) in the bottom quartile of target
expression; and (3) isoprenol titer greater than $6 6 . 6 \mathrm { m g / L }$
(approximately $40 \%$ of control isoprenol titer)." Methods, DBTL1-6: "To ensure that
strains used for modeling express dCas9, we discarded strains with dCas9 expression below
$2 5 \%$ of the control in any of the replicates. Strains were discarded if any individual
POI level was above $50 \%$ that of the control in any of the replicates to ensure that
strains used for modeling showed target downregulation." So the mirrored criteria are
target downregulation, dCas9 expression and a DBTL0 titer floor of 66.6 mg/L.

**(b) What the owner said on 2026-11-17, relaying the collaborators (not a mirrored
source).** The column is about whether a strain passed QC checks, including growth, and
whether the cells were robust enough to yield viable proteomics data. No sentence of
`paper.md` or the SI says this, so it is attributed and never quoted as the paper's.

Either reading changes no record: "Data used to train the active learning model was
filtered according to the method above; however, no data was excluded in our analysis."
Before today the loader docstring and this note said only that the column reports whether
the designed knockdown was realized, which is (a) narrowed to one of its three criteria.

### Verification, reworked over replicate groups

The released means became L4 oracles the per-replicate records must reproduce, and the
per-record `n` rules became rules over replicate GROUPS:

- `campaign_titers_vs_released_sheet` (new, L4): the multiset of stored
  `(replicate_id, titer)` pairs IS the multiset `Figure 4b` releases for its non-control
  rows.
- `panel_titers_vs_released_sheets` (L4): per culture now, joined by `replicate_id`, at
  tolerance 0.
- `single_guide_titer_vs_supplementary_data_1` (L4): the released per-target mean is the
  mean of one released GROUP of stored cultures of that target, so the rule searches that
  target's cultures for a subset of a released group size (3, or the 6 of a strain cultured
  twice over) whose mean matches. Four targets need the 6 (`PP_0812`, `PP_0813`, `PP_4678`,
  `PP_4679`, whose DBTL0 strains were cultured six times) and two need the search because
  the cycle is not a stored field (`PP_0815` and `PP_1317`, screened in DBTL0 and DBTL3).
  All 120 join.
- `ko_array_titer_vs_results_text` (L4): the Results text states a strain mean, so it is
  compared against the mean over that strain's three stored cultures.
- `stored_target_profile_vs_released_sheet`, `overexpression_proteome_vs_released_sheet`,
  `stored_campaign_profile_vs_deposited_matrix` (L4): per `(replicate_id, protein)` cell at
  tolerance 0, not per protein of an aggregate.
- `records_are_cultures_in_the_released_replicate_groups` /
  `records_are_replicates_in_the_released_triplicates` /
  `records_are_cultures_of_the_deposited_matrix` (L3, replacing
  `every_sample_is_a_biological_triplicate`): every record is one labeled replicate with
  no dispersion, and the per-genotype group sizes are the pinned measured histograms.
- `one_record_per_genotype_and_replicate_id` (new, L1) with
  `TITER_DUPLICATED_REPLICATE_KEYS`.
- `strain_count_reconciles_with_the_papers_472` (L1) now asserts the paper's own arithmetic
  directly: 1,416 campaign cultures / 3 = 472.
- the two shared verifiers gained `replicate_id_names_one_replicate` (L3,
  `torchcell/verification/product_titer.py` and `protein.py`): a record carrying a
  `replicate_id` is one replicate with no dispersion, and an aggregate carries no label.
  `replicate_id` is read with `.get`, so every other dataset of both families keys and
  passes exactly as before.

### The measured replicate groups, and the store's own verdicts

A group here is one GENOTYPE, which is coarser than the released group, because neither
phenotype class has a field for the DBTL cycle or for the released sample. Measured on the
pinned bytes and pinned in the module:

| store | per-genotype group sizes | what the non-triplicates are |
|---|---|---|
| titer, campaign half | `{3: 332, 6: 67, 9: 2}` | a construct screened in two or three cycles contributes both or all three of its triplicates to one group; seven of the 6s are instead one strain cultured six times |
| titer, panel half | `{2: 2, 3: 25, 6: 2, 9: 2}` | `PP_0378` and `PP_3416` carry no R3 row; two genotypes are released by two sheets each (Δ PP_0815 + PP_0815 sgRNA, and Δ PP_0812-15 + PP_0815 sgRNA); `PP_0977` and `PP_1638` are three independent cultures each |
| panel proteome | `{3: 15, 9: 2}` | the same two repeated-culture strains |
| campaign proteome | `{3: 334, 6: 66, 9: 1}` | the same cross-cycle merging, minus the nine cultures the deposit lacks |

Built into a throwaway root on 2026-11-17 against the real raw mirror, each store's own
`verify_build` verdict is PASS across L0-L4: titer 1,525 records over 20 rules, panel
proteome 63 over 11, campaign proteome 1,407 over 13, fold change 16 over 13. The counts
the accounting proves: titer 1,506 source rows = 1,416 stored + 90 control references, plus
109 panel cultures stored and 36 induced cultures dropped (1,561 candidates = 1,525 kept +
36 dropped); campaign proteome 1,497 deposited cultures = 1,407 stored + 90 control
references.

## 2026.11.24 - A single culture's missing dispersion is `not_applicable_single_measurement`

The per-culture and per-replicate records gapped their missing dispersion as `not_reported_by_primary`, which says the paper could have reported a value and did not. One culture has no dispersion to report, so those gaps now carry the new `ProvenanceGapReason.not_applicable_single_measurement` ([[torchcell.datamodels.schema]], 2026.11.24): `titer_uncertainty` and `titer_uncertainty_type` on every titer record, and `protein_abundance_se` on every panel and campaign proteome record. The four yield and productivity gaps keep `not_reported_by_primary`, because the campaign measured titer only, and the references keep their aggregates unchanged. The notes quoted on each gap are unchanged.

Rebuilt into the throwaway root `$DATA_ROOT/tmp/scratch/per-replicate-carruthers-v2/` on 2026-11-24 against the real raw mirror, with the gap reasons counted over every stored record:

| store | records | `verify_build` | gaps by reason |
|---|---|---|---|
| titer | 1,525 | PASS | `titer_uncertainty` and `titer_uncertainty_type`: 1,525 each, `not_applicable_single_measurement`; four yield and productivity fields: 1,525 each, `not_reported_by_primary` |
| panel proteome | 63 | PASS | `protein_abundance_se`: 63, `not_applicable_single_measurement` |
| campaign proteome | 1,407 | PASS | `protein_abundance_se`: 1,407, `not_applicable_single_measurement` |
| fold change | 16 | PASS | none on the experiment phenotypes |

The synthetic-fixture test of the fabricated-SE titer battery now hands the dataset's LMDB handle back before `load_records` opens its own, since `len` had opened it and LMDB refuses a second open of one environment in a process (the CI failure on PR #1181).

## 2026.11.25 - The code release is mirrored, and its stated inducer unit stores the 36 induced cultures

The gaps PR #1181 left are tracked in #1200 and #1201. This section closes the two of them that need neither a schema change nor an owner decision: the authors' code release is now in the raw mirror with a retrieval record per file, and the unit it states for the overexpression panel's inducer dose makes the induced arm of both families storable.

### The code release, mirrored under `code/`

The Code availability statement names it: "All code required to reproduce this study, including ART, automation workflows, and figure generation, is provided as Jupyter Notebooks and can be accessed at https://github.com/JBEI/Isoprenol_CRISPRi or https://doi.org/10.5281/zenodo.1717868466" (`paper.md` L224; the trailing `66` is the reference marker). Retrieval is scriptable, so it carries the `git_repository` method rather than the Dryad deposit's `manual_browser`: `fetch_code_release()` clones `JBEI/Isoprenol_CRISPRi` at commit `3ceecf8a6f70c84d088e34c0c68b991e27b0d117` (the commit the Zenodo archive snapshots), reads each file out of that commit's tree and verifies it against its pinned sha256. Nine files, 132 MB:

| mirror path | bytes | what it is |
|---|---|---|
| `code/Fig_S12.ipynb` | 163,729 | the notebook that builds Supplementary Figure 12, and the only released statement of the inducer unit |
| `code/pSTABL1_GCFID.csv`, `code/pSTABL2_GCFID.csv` | 872, 873 | the titer tables it plots, together a row-for-row re-export of `Supplementary Figure 12bd` |
| `code/pSTABL1_proteomics.csv`, `code/pSTABL2_proteomics.csv` | 5,430, 14,676 | the per-protein tables it plots, together a re-export of `Supplementary Figure 12ac` |
| `code/DBTL0.csv` | 83,414,123 | DBTL0's per-replicate proteome, 414 sample-replicates |
| `code/DBTL1.csv` | 37,834,106 | DBTL1's, 192 sample-replicates |
| `code/Fig6_Targets.csv`, `code/Fig6_Nontargets.csv` | 5,233,005, 5,198,305 | 30 + 30 KO sample-replicates over 2,112 proteins on a `Counts_sum` basis |

The five Figure S12 files are linked into `raw/` of both families that store the panel, so the unit is proven against sha256-verified bytes at build time, not against the mirror by path. The other four are mirrored and read by no loader yet; what they hold beyond the Dryad deposit is measured below.

### The inducer unit: micromolar, from the authors' figure code

`Supplementary Figure 12bd` and `12ac` release an `Inducer concentration` column of bare numbers (0, 31.25, 62.5, 125, 250, 500, 1000), and the Methods name the inducer without a dose: "The vector amplicons, designed for salicylic acid induction of the inserted genes, were digested with dpnI (Thermo Fisher Scientific), assembled (NEBuilder HiFi Assembly Cloning Kit, NEB), and, as before, cloned into XL-1-blue competent cells." On that evidence the six induced levels of both panels were dropped by a stated rule, `inducer_concentration_has_no_released_unit`, which cost 36 titer cultures and 36 proteome sample-replicates (#1064, #1200 item 3).

The code release states the unit. Each of the four figure cells of `Fig_S12.ipynb` labels its x axis with that column's value and the unit, verbatim:

```python
df["Strain_Conc"] = df["Strain"] + ": " + df["Inducer concentration"].astype(str) + " µM"
```

`assert_overexpression_unit_source()` runs at build time in both families and proves the three statements that make this a statement about the numbers the loader stores:

1. the line occurs in exactly 4 of the notebook's code cells, one per published panel;
2. `pSTABL1_GCFID.csv` + `pSTABL2_GCFID.csv` are `Supplementary Figure 12bd`'s 48 rows, cell for cell (measured: 48 of 48, zero differing);
3. `pSTABL1_proteomics.csv` + `pSTABL2_proteomics.csv` are `Supplementary Figure 12ac`'s 144 rows, cell for cell (144 of 144).

So `INDUCER_UNIT` is `ConcentrationUnit.micromolar`, sourced to `code/Fig_S12.ipynb` with that file's sha256, and every induced culture of both panels is stored with a `SmallMoleculePerturbation` of salicylic acid at its released level. The inducer resolves through the compound-identity layer as the label `salicylic acid` with a typed gap on its InChIKey: the table's nearest row is the anion `salicylate` (InChIKey `YGSDEFSMJLZEOE-UHFFFAOYSA-M`), and the acid and its conjugate base are not one chemical entity, so no identifier is asserted for the species the Methods name. At level 0 no inducer was added and the environment carries no salicylate dose, so the uninduced environment is byte-identical to the one those cultures carried before.

A culture's `replicate_id` in the titer family is now `<Strain>/<Inducer concentration>/<Replicate>`, all three cells verbatim: the sheet prints `R1`..`R3` once per level, so the label alone repeats seven times per strain and the level is what tells those cultures apart. The six uninduced records' labels change accordingly (`pSTABL1 (PP_2208-09)/R1` becomes `pSTABL1 (PP_2208-09)/0/R1`). The proteome family needs no change: its sample names (`pSTABL1_Condition_3`) already carry the condition. Each record's reference stays its own label's `Control` sample, which the sheet releases uninduced at every level, so a reference environment carries no dose even where its records' do.

### Counts, built against the real mirror

Built into `/bulk/torchcell-scratch-overflow/per-replicate/per-replicate-carruthers2025-gaps/` (the brief's `$DATA_ROOT/tmp/scratch` is on a nearly full disk), with `origin/main`'s loader built into the `before/` subdirectory of the same root for the comparison:

| store | before | after | added | `verify_build` |
|---|---|---|---|---|
| titer | 1,525 | 1,561 | 36 induced overexpression cultures | PASS, 20 rules |
| panel proteome | 63 | 99 | 36 induced sample-replicates | PASS, 12 rules |

Measured on those two builds: every one of the 1,525 and 63 records before is still present with the same genotype, environment and value; 6 titer records changed their replicate label as described; nothing else changed. Grouping the 42 stored overexpression titer cultures by `(genotype, environment)` and taking the mean reproduces the sheet's own per-(label, level) mean with a maximum absolute difference of 0.0 over all 14 groups. The store's `(genotype, environment)` groups are 444 with sizes 2, 3, 6 and 9, so no group mixes two doses. The six `Control` cultures stay the panel's reference, not records (`CONTROL_AS_RECORD`). `build_accounting.json` now records `dropped_records` 0 for both families, and the drop rule `inducer_concentration_has_no_released_unit` is gone.

### What the four unread code-release tables hold (#1200 item 4, measured here)

The percent column of `DBTL0.csv` and `DBTL1.csv` is the same quantity the campaign store holds: over the 387 and 183 cultures those two files share with the Dryad matrix, all 1,022,112 percent cells are exactly equal (maximum absolute difference 0.0), and every accession they carry is in the Dryad matrix bar one contaminant (`O77727`, sheep keratin, in `DBTL1.csv` only). Beyond the matrix they hold:

- **`DBTL1.csv`: 9 `_Bat2` cultures** of `PP_0814_PP_4192`, `PP_0814_PP_4862` and `PP_2137_PP_4189`. Those three constructs are exactly the three cycle-1 strain-cycles whose titer sheet releases six cultures (R1 to R6) while the Dryad proteome releases three, so they are a second batch of the same three strains. Whether `Bat2-R1` is the titer sheet's `R4` is NOT determined by any released column, and nothing needs it to be: they are 9 distinct cultures of stateable genotypes, storable with their own label as `replicate_id`. Not stored here, because the campaign family is the only consumer and a change to it rebuilds a 1,407-record store with its own crosswalk and percent-sum invariants; that is its own change.
- **`DBTL0.csv`: 27 cultures** the Dryad matrix lacks: `PP_1607_NT1` R4 to R6, `PP_1607_NT2`, `PP_1607_NT3`, `PP_1607_NT4`, `PP_4194_NT3` (15 cultures), and `PP_1607_NT1_xylS_Pm` through `PP_1607_NT4_xylS_Pm` (12). Under the served reading of an `NT<n>` token (a non-targeting filler guide occupying an array position, `parse_construct`) the first 15 are the same genotypes the titer family already stores for `PP_1607_NT1` and `PP_4194_NT2`, so extending that reading to `NT2` to `NT4` is the owner's call rather than a measurement. The `xylS_Pm` token is defined in no mirrored file and in no file of the code release, so those 12 cultures have no stateable genotype. The matrix also holds 6 cultures (`PP_0812`, `PP_0813`) that `DBTL0.csv` does not, so the code file is not a superset.
- **`Fig6_Targets.csv` and `Fig6_Nontargets.csv`: 60 sample-replicates** (10 samples x 3 replicates each) over 2,112 proteins, keyed `Counts_sum`. They are the inputs to Figure 6b, whose released log2 fold changes the fold-change family already stores. The 30 `Fig6_Nontargets.csv` cultures carry a non-targeting sgRNA, so they hit the same blocker as every other control (`CONTROL_AS_RECORD`); the 30 `Fig6_Targets.csv` cultures would need a new dataset class and a `Counts_sum` measurement type whose basis no mirrored statement defines.

`Off-Target_Proteomics.csv` of the code release holds the same zero cells as `Supplementary Figure 13abc`, which is #1201's finding and is left alone by owner instruction: the censoring field is a schema decision.

## 2026.12.19 - Which dCas9 vector each culture carries (#1216)

The owner, 2026-12-19:

> does the paper report the plasmid update? if so we want this as part of the source and would need to update this dataset for the database.

It does, in four places, and the store now carries it per culture. Before this change the loader asserted ONE vector identity for all seven cycles (`DCAS9_SOURCE`, quoting pIY989's part string), so the 1,012 DBTL3-6 titer cultures were stored under a plasmid the release says they do not carry, and the same sgRNA array measured in DBTL2 and again in DBTL3 was stored as one material when the authors re-measured it precisely because the material had changed.

### What the source releases

The Results, `paper.md` (sha256 `ca9a8a2593d2ae3ab3bacfb767e797ece2bdaa0228a4f798f1c38e1af73ef88d`):

> Notably, we suffered $40 \%$ failure in DBTL2 strains owing to low dCas9 expression (Supplementary Fig. 6). Following DBTL2, we repaired the dCas9 vector to eliminate a redundant linker and reduce spurious recombination during adaptation, thereby increasing dCas9 fidelity. DBTL3 was then repeated with the same sgRNA arrays from DBTL2, with a noted $2 5 \%$ improvement in dCas9 fidelity.

and, in the same paragraph, the reason the vector is a modeling fact rather than a footnote: "models after DBTL3 were trained only on data from the improved dCas9 plasmid". The Methods name both vectors and no third: "The dCas9-harboring vectors pIY989 or pDBTL3-Template also expressed sfGFP flanked by BsaI recognition sites, enabling fluorescent screening of successful transformants."

**Supplementary Data 4 (MOESM7, `si/si7.xlsx`, sha256 `ddf4badd0cfa60147a6db186bf81ab19eb78683ff9fc8342bbc4de305532d63d`)** is "Supplementary Table 4: List of CRISPRi arrays built during cycles DBTL1-6": a title row, a blank row, then the header `Plasmid Name`, `JBEI Accession No.`, `DBTL Cycle`, `Construct`, `# sgRNAs`, `Vector`. Measured on those bytes: **360 arrays, 60 in each of DBTL1-6**, every row carrying its own JBEI accession (360 distinct), and the `Vector` cell constant inside every cycle, `pIY989` for DBTL1-2 and `DBTL3-6_Vector` for DBTL3-6, with no mixing. A `si_expected` line written in an earlier pass said this table "covers cycles 1 and 3-6 only (no DBTL2)"; that was wrong and is corrected here, DBTL2's 60 arrays are in it.

**Supplementary Data 3 (MOESM6, `si/si6.xlsx`, sha256 `e6704d6176d61c76f12243e8248bcff0767d7d57c6a0737da07d5574072c4759`)** carries each vector's accession and description:

| plasmid | JBEI accession | description | reference |
|---|---|---|---|
| `pIY989` | `JBx_249165` | `pRSF1010-Gm-NagR-pNagAa-dCas9-thrLABC-sfGFP` | 1 (a prior study) |
| `pDBTL3-6_Vector` | `JBx_273384` | `pRSF1010-Gm-L7-NagR-pNagAa-dCas9-thrLABC-sfGFP` | This study |

The same table holds the 125 single-locus DBTL0 plasmids, every one described as `pRSF1010-Gm-NagR-pNagAa-dCas9-thrLABC-<PP locus>` under reference 1, the non-target `pIY1006`, the 14 `OTS_Screen_*` off-target plasmids described as `pRSF1010-Gm-L7-NagR-pNagAa-dCas9-thrLABC-<PP locus>` ("This study"), the 16 Cpf1 knockout plasmids, the two Stabl overexpression plasmids and the RFP control. **None of those rows has a vector column.**

### How it is modeled, and why there

`CrisprConstruct` gains two optional fields, `effector_vector_name` and `effector_vector_accession`, beside the `effector_plasmid_ref` that was already there for the same plasmid at sequence fidelity. The construct is where the guide plus effector material already lives, which is where constitution principle 4 puts a present plasmid and principle 9 puts a property of one. Two fields rather than one because this release spells the repaired vector three ways, `DBTL3-6_Vector` in Supplementary Table 4, `pDBTL3-6_Vector` in Supplementary Table 3 and `pDBTL3-Template` in the Methods: the stored name is Supplementary Table 4's own cell verbatim, because that is the cell that says which vector an array was built in, and the accession is what ties the spellings together. The schema-change record is `database/schema_changes/2026-12-19-crispr-construct-effector-vector.json`, kind `additive_field`, no sign-off needed; the impact report is 81 impacted datasets and 0 breaking, and `rebuild_scope` is `full_kg_rebuild`.

The alternative of adding `ProvenanceGapMixin` to `CrisprConstruct` is recorded as rejected: an optional-by-construction field's absence already means "the release does not carry it" under the schema policy's Rule 3, the graph's `crispr construct` node carries no `serialized_data` so a gap would be invisible to a graph consumer, and it would put `provenance_gaps` on every CRISPR record in the repository to document one dataset's silence. The silence is instead a typed `ProvenanceGap` per group in `preprocess/dcas9_vector_gaps.json`, with its reason (`not_reported_by_primary`), its `looked_in` (Supplementary Table 4 with its sha256) and its quote.

### The join, measured

`dcas9_vectors_by_cycle()` reads both workbooks out of the raw mirror and refuses a cycle whose `Vector` cells are not all one value, so a release that mixed two vectors inside a cycle could not be flattened; each cell is then resolved to its Supplementary Table 3 row by the cell verbatim or by the cell with a leading `p`, and that row's description must name dCas9.

| DBTL cycle | released `Vector` cell | accession | arrays released | titer cultures stored | campaign-proteome cultures stored |
|---|---|---|---|---|---|
| 0 | none (table starts at DBTL1) | - | - | 375 | 375 |
| 1 | `pIY989` | `JBx_249165` | 60 | 180 | 171 |
| 2 | `pIY989` | `JBx_249165` | 60 | 177 | 177 |
| 3 | `DBTL3-6_Vector` | `JBx_273384` | 60 | 162 | 162 |
| 4 | `DBTL3-6_Vector` | `JBx_273384` | 60 | 171 | 171 |
| 5 | `DBTL3-6_Vector` | `JBx_273384` | 60 | 174 | 174 |
| 6 | `DBTL3-6_Vector` | `JBx_273384` | 60 | 177 | 177 |

Two things the join does NOT do. It is per cycle, not per array, because 11 measured `(construct, cycle)` pairs of `Figure 4b` have no row in Supplementary Table 4 at their cycle (`PP_0815_PP_1317` in DBTL2 and DBTL3, `PP_0812_PP_0815`, `PP_0813_PP_4191`, `PP_0815`, `PP_1317` in DBTL3, `PP_0368_PP_0812_PP_0815`, `PP_0528_PP_4192`, `PP_0751_PP_0815_PP_4191`, `PP_0815_PP_1506_PP_4191`, `PP_0815_PP_4191` in DBTL6; four of them appear in the table under an earlier cycle), and 27 rows of the table were built and never measured. The table lists what was BUILT, the Source Data lists what was MEASURED, and the `Vector` cell is a per-cycle fact in it. The array plasmid's own accession is in `preprocess/pass_filter.csv` per culture, not on the record, for that reason.

### Which groups carry no vector, and why that is not a guess

| group | records | why |
|---|---|---|
| DBTL0 campaign cultures (titer) | 375 | Supplementary Table 4 does not cover DBTL0 |
| DBTL0 campaign cultures (campaign proteome) | 375 | the same |
| the four Source Data panels' CRISPRi cultures | 97 | no released cell names a vector for a KO-background guide, a KO array or an off-target guide |
| the off-target proteome panel | every CRISPRi record | the `OTS_Screen_*` plasmids have no vector column |
| the fold-change contrasts | all 16 | `Figure 5b`'s columns are keyed by target with no DBTL cycle, so nothing joins them to a `Vector` cell |

The lineage IS readable from the part strings, and that is exactly why the name is not written from them. DBTL0's plasmid descriptions are pIY989's part string with the guide in the sfGFP slot and no `L7`; the `OTS_Screen_*` descriptions carry `L7`; and `si1.md` says "DBTL0-2 occurred across homologous linkers that flanked dCas9, resulting in a plasmid that lacked dCas9 altogether" beside "The dCas9 plasmid was re-engineered after DBTL2 to improve fidelity." Together those make DBTL0's backbone the pre-repair one beyond much doubt. A part string and a cycle range are still not a released `Vector` cell, so the field stays absent and the inference is recorded in `DCAS9_VECTOR_PRE_REPAIR_CYCLES.note` and in the gap ledger rather than in a field.

### The L7 question, and how it is resolved

The Results say the repair "eliminate[d] a redundant linker" while the repaired plasmid's released description ADDS a part, `pRSF1010-Gm-NagR-pNagAa-dCas9-thrLABC-sfGFP` becoming `pRSF1010-Gm-L7-NagR-pNagAa-dCas9-thrLABC-sfGFP`, and Supplementary Table 2 lists `Linker7_F` / `Linker7_R` plus the `Linker7_Insert_F` / `Linker7_Insert_R` pair, exact reverse complements of 70 bp each, so L7 is a defined 70 bp part inserted as an annealed duplex. The Supplementary Figure 5 caption settles it, `si/si1.md` (sha256 `2f83cfecc539e6607e33c51c420fb0be95c335a494cba6ef485eb5cb627ea0a5`):

> DBTL0-2 occurred across homologous linkers that flanked dCas9, resulting in a plasmid that lacked dCas9 altogether. This failure mode was repaired in DBTL3 onwards by replacing the flexible linker, “L1”, with a different linker, “L7”, which tended to improve dCas9 fidelity.

So the repair is a REPLACEMENT, L1 to L7, and the two statements are not in conflict: pIY989's own description names no linker at all, so what the repaired name adds is a part the old name never spelled. What stays unstated, and is recorded as a typed uncertainty on `DCAS9_VECTOR_LINKER` rather than reconstructed, is **where L1 sat in pIY989's part string**: no mirrored file gives pIY989's linker position, and no released sequence of either plasmid exists (the data statement defers plasmid sequences to the JBEI registry, which answers 403 to an anonymous request). The stored facts are therefore the two released vector names and their accessions, never a part order this loader worked out.

### Verification and counts

`_l4_titer_dcas9_vector_vs_released_table` and `_l4_campaign_proteome_dcas9_vector_vs_released_table` join each built store back to Supplementary Table 4, re-read from the raw mirror, and assert three things per culture: every CRISPRi construct of one record carries ONE vector (a record is one culture, which carries one plasmid); every stored `(name, accession)` pair is one the two tables release; and the per-vector record histogram equals the released per-cycle culture counts mapped through the table's own per-cycle vector, with the absent group counted. A build that gave one cycle the wrong vector moves two of those counts.

All four dev stores were rebuilt with `--retire-existing --verify` on 2026-12-19 and every record count is unchanged:

| store | records before | records after | `verify_build` |
|---|---|---|---|
| titer | 1,561 | 1,561 | PASS, 21 rules |
| panel proteome | 99 | 99 | PASS |
| campaign proteome | 1,407 | 1,407 | PASS |
| fold change | 16 | 16 | PASS |

The titer store's new L4 row reads: 1,416 CRISPRi cultures over `('DBTL3-6_Vector', 'JBx_273384')` 684, `('pIY989', 'JBx_249165')` 357 and `(None, None)` 375, which is exactly what the released per-cycle `Vector` cells give. The campaign-proteome store's reads 684 / 348 / 375 over its own 1,407 cultures.

### The served graph

Supplementary Data 3 and 4 are now in the raw mirror with a `pmc_cloud` retrieval record each (both are directly scriptable from the PMC Article Datasets bucket), linked into `raw/` of the two families that read them and verified against their pins at build time. The `crispr construct` graph node class gains the two properties, so the served graph needs a **full rebuild** to carry this: an incremental admission cannot add a property to an existing node class, and every served dataset's schema closure reaches `CrisprConstruct` through the `GenePerturbationType` union, so all of them read stale. The PR carries the `schema-breaking` label and the record's `rebuild_scope` is `full_kg_rebuild`.

## 2026.12.20 - Where L7 comes from: the deferral to Yunus, and the one accession the two sources disagree on

The previous section left two things open: where `L1` sat in pIY989, and whether anything
in our own files says what `L1` and `L7` ARE. Carruthers releases no plasmid sequence, so
the only route was the paper's own deferral. Supplementary Reference 1 of `si/si1.md`
(sha256 `2f83cfecc539e6607e33c51c420fb0be95c335a494cba6ef485eb5cb627ea0a5`, line 175) is:

> 1. Yunus, I. S. et al. Predictive genome-wide CRISPR-mediated gene downregulation for enhanced bioproduction. bioRxiv (2025).

and Supplementary Table 3 (`si/si6.xlsx`, sha256
`e6704d6176d61c76f12243e8248bcff0767d7d57c6a0737da07d5574072c4759`) lists pIY989 with
Supplementary Reference `1` while pDBTL3-6_Vector reads `This study`. The `pIY` prefix is
that first author's initials, and we already hold the paper in the mirror under
`yunusPredictiveCRISPRmediatedGene2026`.

**Version caveat, stated because the chain depends on it.** Carruthers cites the bioRxiv
preprint. Our mirror holds the PUBLISHED article (Metab. Eng., doi
`10.1016/j.ymben.2025.11.007`), so every quote below is from the published supplementary
information, not from the preprint Carruthers read. We have not compared the two versions;
no preprint copy is in the mirror.

**How the Yunus SI was read, recorded because it is not the usual path.** `si/si1.docx`
(sha256 `daa2c91d0ec7b4560e086517bbdbcbf845c060f0f201c294c5ddef2399b963a9`, 3,517,548
bytes) is a Word document, not a PDF, so it was not run through MinerU. It was read by
unzipping the OOXML container and stripping tags from `word/document.xml` (6,121,447
bytes), breaking paragraphs on `</w:p>`, with `zipfile` and `re` only. That is a lossless
read of the authored text; nothing was OCR'd and nothing was inferred from a rendering.

**The artifact is already in the mirror manifest, so there is no provenance gap to close.**
`$DATA_ROOT/torchcell-library/yunusPredictiveCRISPRmediatedGene2026/manifest.json` records
it with a full retrieval record, and the key reads `provenance_complete: true`:

```json
{
 "path": "si/si1.docx",
 "role": "si_data",
 "bytes": 3517548,
 "sha256": "daa2c91d0ec7b4560e086517bbdbcbf845c060f0f201c294c5ddef2399b963a9",
 "source": "https://ars.els-cdn.com/content/image/1-s2.0-S1096717625001740-mmc1.docx",
 "original_filename": "mmc1.docx",
 "retrieval": {
  "method": "direct_url",
  "source_url": "https://ars.els-cdn.com/content/image/1-s2.0-S1096717625001740-mmc1.docx",
  "retriever": "torchcell.literature.retrieve.elsevier_mmc",
  "params": {"pii": "S1096717625001740", "filename": "mmc1.docx"},
  "sha256": "daa2c91d0ec7b4560e086517bbdbcbf845c060f0f201c294c5ddef2399b963a9",
  "retrieved_at": "2026-10-07T11:44:21.268547+00:00",
  "last_check": null
 },
 "processing": null
}
```

The recorded digest equals the bytes read here, and `SHA256SUMS` beside it carries the
same line. What the record does NOT carry is a `processing` block, because the file was
deposited rather than OCR'd. The docx read above is a processing step whose recipe now
lives in this note and in `_docx_paragraphs` of the test module rather than in the
manifest, which is the honest state: the manifest pins the retrieved bytes, and the
extraction recipe is in code that re-derives the same table on every run.

### The linker table, and the measured decomposition of Carruthers' L7 insert

The Yunus SI states the cloning method and the linker set:

> The sgRNA is cloned into the destination vector pIY989 (pRSF1010-Gm-nagR-dCas9-sfGFP) using a linker-based cloning method (Storch et al., 2015).

and, further down the same protocol:

> Prefix and suffix linkers are synthesized as pairs of oligos, with six pairs of linkers available (see the table below). Each prefix and suffix linker pair features complementary overhang sequences.

Its table gives 24 oligos: six linkers numbered 1, 2, 3, 5, 6 and 7 (there is no 4), each
in a prefix (`P`) and a suffix (`S`) half, and each half as a 37 nt long oligo (`_L`) plus
a 12 nt adapter oligo (`_A`). Measured on the parsed bytes, every `_A` is the exact reverse
complement of its own `_L` positions 4 to 16, which leaves each half-linker a 4 nt 5'
overhang: `CTCG` for every suffix half, `GGAC` for every prefix half. That is the
half-linker architecture, not an interpretation.

Carruthers' Supplementary Table 2 of oligonucleotides (`si/si5.xlsx`, sha256
`cae6a4c0c452adcf49562b44734fbd3a6b7f2f85990df90cce1cf4e254096529`, 104 named oligos)
holds `Linker7_Insert_F` and `Linker7_Insert_R`, exact reverse complements of 70 bp each.
Both decompose exactly into Yunus' linker-7 oligos:

| strand | interval | length | part | sequence |
|---|---|---|---|---|
| `Linker7_Insert_F` | `[0:9)` | 9 nt | flank, not in the linker table | `CAATTGAGG` |
| | `[9:46)` | 37 nt | Yunus `7S_L`, exact | `CTCGAACTTTTACGGGTGCCGACTCACTATTACAGAC` |
| | `[46:58)` | 12 nt | Yunus `7P_A`, exact | `TTACTACAATCT` |
| | `[58:70)` | 12 nt | flank, not in the linker table | `GTCCGCTTATCG` |
| `Linker7_Insert_R` | `[0:8)` | 8 nt | flank, not in the linker table | `CGATAAGC` |
| | `[8:45)` | 37 nt | Yunus `7P_L`, exact | `GGACAGATTGTAGTAAGTCTGTAATAGTGAGTCGGCA` |
| | `[45:57)` | 12 nt | Yunus `7S_A`, exact | `CCCGTAAAAGTT` |
| | `[57:70)` | 13 nt | flank, not in the linker table | `CGAGCCTCAATTG` |

Reassembling each strand from its four blocks reproduces the released oligo byte for byte.
Because the two strands are reverse complements, the two tilings are offset readings of one
duplex, so taking the UNION of all four linker-7 oligo hits on the forward strand is the
honest coverage statement: positions `[9:62)`, which is **53 of 70 bases**. The remaining
17 bases are the two flanks, `CAATTGAGG` at the 5' end and `GCTTATCG` at the 3' end, and
they are NOT in the linker table.

**This corrects the 2026.12.19 section**, which read "L7 is a defined 70 bp part inserted
as an annealed duplex". The 70 bp is the INSERT OLIGO, not the linker: 53 of its 70 bases
are linker-7 sequence and 17 are primer annealing sites. The annealing itself remains an
inference from the oligo names and the exact reverse complementarity; no mirrored sentence
states it.

Those 17 bases are not unexplained, they are explained inside Carruthers' own table: the 3'
16 nt of `Linker7_Insert_F` is the 5' 16 nt of the `Linker7_F` primer
(`ATCTGTCCGCTTATCGATGAGCTC`), and the reverse complement of `Linker7_R`'s 5' 17 nt
(`AGTTCGAGCCTCAATTGACATAAGC`) sits at `Linker7_Insert_F` position 0. The flanks are the
annealing sites of the flanking primers that amplified the insert.

**The match to linker 7 is unique.** Across all 24 Yunus linker oligos searched in both
orientations against all 104 Carruthers oligos there are exactly 8 hits, all four
linker-7 oligos in the two `Linker7_Insert` oligos and nothing else. Linkers 1, 2, 3, 5 and
6 produce zero hits anywhere in the Carruthers oligo table, and no linker oligo sequence
appears in `paper.md`, `si/si1.md`, `si/si2.md`, `si/si3.md` or `si/si8.md` either.

So `L7` is now MEASURED against a second mirrored artifact rather than taken on the name:
Carruthers' `Linker7_Insert_F` carries Yunus' linker-7 half-linker oligos at exact offsets,
and no other linker's.

### What can and cannot be said about `L1`

Nothing in either paper states that Carruthers' `L1` is Yunus' linker 1.

- Carruthers names `L1` and `L7` exactly once each, both in the Supplementary Figure 5
  caption (`si/si1.md` lines 87 to 89). Neither appears in `paper.md`.
- Carruthers' oligo table holds no `Linker1_*` oligo of any kind, and no L1 sequence
  exists in any mirrored Carruthers byte.
- The Yunus SI never uses the `L<n>` notation at all. Its linkers are `1S`/`1P` through
  `7S`/`7P`; the only `L1` and `L7` strings in that document are the ribosomal proteins
  "50S ribosomal protein L1" and "50S ribosomal protein L7/L12".
- Storch et al. 2015, the BASIC standard Yunus cites, is in neither the torchcell mirror
  nor the 2,351-item Zotero library, and its full text is not open access (ACS answers 403;
  Europe PMC's record for it reads `isOpenAccess: N`, `inPMC: N`), so we cannot read what
  it names its linkers. In the readable BASIC literature (Haines et al. 2022 PMC9664905,
  Storch and Haines 2020 PMC7476404) the linker names are `LMP`, `LMS`, `UTR1-RBS3` and
  `BSEVA_L1`; no numbered `L1` through `L7` series appears, and no sentence calls a linker
  `L1` a "flexible linker". Nothing was added to Zotero to check this.

**Hypothesis (untested): Carruthers' `L1` is Yunus' linker 1.** The support is the shared
numbering scheme, which the measured L7 match proves is the right scheme to read `L7` by,
plus the fact that pIY989 is Yunus' own destination vector. That is naming evidence, not
sequence evidence. No sequence, no part position and no statement anywhere in our files
confirms it, so it stays a hypothesis, and `DCAS9_VECTOR_LINKER` continues to store the
released vector NAMES rather than a reconstructed part order.

**Hypothesis (untested), kept separate from the measurement above:** the 70 bp insert is a
double-stranded fusion of linker 7's suffix long oligo with its prefix adapter, rather than
the two half-linkers the BASIC protocol anneals separately. The offsets support the
composition; nothing mirrored states the assembly route, and no plasmid sequence exists to
check it against.

### The one cell the two sources disagree on: pIY989's accession

Carruthers' Supplementary Table 3 and Yunus' Supplementary Table S6 overlap heavily, and
the overlap agrees almost perfectly. Parsed from the pinned bytes: 229 Carruthers rows
carry an accession, 475 Yunus rows do, 192 of the Carruthers accessions also appear in
Yunus, and **exactly one accession is assigned to a different plasmid by the two sources**.
It is the one this loader stores.

| source | plasmid | accession | description |
|---|---|---|---|
| Carruthers Supplementary Table 3 | `pIY989` | `JBx_249165` | `pRSF1010-Gm-NagR-pNagAa-dCas9-thrLABC-sfGFP` |
| Yunus Supplementary Table S6 | `pIY989` | `JBx_249567` | `pRSF1010-Gm-NagR-pNagAa-dCas9-thrLABC-sfGFP` |
| Yunus Supplementary Table S6 | `pIY993` | `JBx_249165` | `pJET-J23119-sfGFP-dCas9 handle and terminator` |

Yunus' main text agrees with its own table, `paper.md` of
`yunusPredictiveCRISPRmediatedGene2026` (sha256
`32ab4cd3753a930c6ad983809e7083a06159b7b0feb6b5252ace180273bbe563`, line 53):

> Hybridized oligo was digested with BsaI (New England Biolabs) and ligated to PaqCI-digested pIY993 plasmid (JBx_249165). The resulting plasmid was digested with BsaI and cloned into pIY989 plasmid (JBx_249567).

So three Yunus statements, the S6 row for pIY989, the S6 row for pIY993 and the Methods
sentence, place `JBx_249165` on the pJET sgRNA storage plasmid and `JBx_249567` on the
dCas9 destination vector, against the one Carruthers cell that places `JBx_249165` on
pIY989. The two sources AGREE on pIY989's part string; the released description is
identical in both tables.

**Both are recorded and neither is preferred, as with the IY1449b genotype.** The stored
`effector_vector_accession` stays `JBx_249165` for pIY989, because it is the cell the
dataset's own release prints and this store serves that release, and because no sequence is
retrievable from either side to adjudicate. The disagreement is a `report`-class finding
about a cross-reference identifier, not a measurement, and it changes no record. Which
accession the JBEI registry actually holds under either id would settle it, and that is
exactly what we cannot read.

A smaller discrepancy worth separating from it: Yunus' Supplementary Note 2 protocol prose
writes the same plasmid as `pRSF1010-Gm-nagR-dCas9-sfGFP`, an abbreviated form of its own
Table S6 string. That is prose shorthand within one document, not a second released
description, so it is not a source disagreement.

### Where the sequences are not

Neither mirror holds a plasmid sequence for `JBx_249165`, `JBx_249567` or `JBx_273384`.
Carruthers defers them to the JBEI public registry, and every route measured on 2026-12-19
is gated: `/rest/parts/{id}` answers 403, `/rest/config/version` 401, and the one ungated
route `/rest/file/{partId}/sequence/genbank` answers an identical HTTP 500 for all five
accessions tried (`JBx_249165`, `JBx_273384`, `JBx_264945`, `JBx_249575`, `JBx_273328`). A
free self-registration account appears to be required. No account was created and no
personal detail was sent to the registry; whether to open one is the owner's call and is
pending. Until then the chain in our own files ends at the oligo tables, which is enough to
identify L7 and not enough to place L1.

### A leftover from the 2026.12.19 figure correction

That section's correction, that the L1-to-L7 sentence is the Supplementary Figure 5
caption and not Figure 6, reached the module docstring and this note but not the two
`SourcedValue.page` strings, which still read "Supplementary Fig. 6 discussion". Measured
on the pinned bytes, the caption begins at `si/si1.md` line 87 and runs through line 89,
and the Supplementary Figure 6 caption begins at line 91. `DCAS9_VECTOR_LINKER.page` and
`DCAS9_VECTOR_PRE_REPAIR_CYCLES.page` now read "Supplementary Figure 5 caption: Modes of
CRISPRi failure across DBTL cycles". Those are provenance pointers, not stored record
values; no record changed.

### A numbering collision in the release, so a reader knows which table is meant

"Supplementary Table 2" names two different tables in this release. Inside `si/si1.md` it
is "Supplementary Table 2: List of Pseudomonas putida strains constructed in this study"
(line 155), which is what `CHASSIS_GENOTYPE_SI` quotes. The oligonucleotide workbook
`si/si5.xlsx` (MOESM5) self-titles its first cell "Supplementary Table 2: List of
oligonucleotides used in this study", while `si/si3.md`'s contents list calls that same
file "Supplementary Data 2". Every reference to the `Linker7_*` oligos in this note and in
the loader docstring means `si/si5.xlsx`.

### Reproducing this

The decomposition, the uniqueness sweep and the two-table accession cross-check were run as
throwaway scripts against the pinned mirror bytes, which are what the sha256 values above
pin. Nothing in the mirror was modified, no stored value changed, and all four dev store
record counts (1,561 / 99 / 1,407 / 16) are untouched by this section, which adds
documentation only.

## 2026.12.20 - pIY989's accession is corrected in the store, on the owner's sign-off

This supersedes the paragraph above that says the stored `effector_vector_accession`
stays `JBx_249165`. It does not. One stored value changed, and nothing else.

### The authorization

The owner, 2026-12-20, verbatim:

> anything proven wrong needs to be corrected. I do want to update.

That sentence is the whole of the authorization, and the change it authorizes is the one
below and no other. It is carried in the code as
`DCAS9_VECTOR_ACCESSION_CORRECTION_SIGNOFF` and is quoted inside
`DCAS9_VECTOR_ACCESSION_DISAGREEMENT.note`, so the reason the store departs from its
release is readable from our own files.

### What changed

`effector_vector_accession` for the DBTL1 and DBTL2 CRISPRi cultures, the ones carrying
`pIY989`, now reads `JBx_249567` instead of Carruthers Supplementary Table 3's
`JBx_249165`. Nothing else moved: `effector_vector_name` is still `pIY989` verbatim (both
sources agree on the name and on the part string), `DBTL3-6_Vector` / `JBx_273384` is
untouched and undisputed (Carruthers is its originating study), the DBTL0 typed
`ProvenanceGap` is unchanged, and the record counts stay 1,561 / 99 / 1,407 / 16.

### Why it is proven wrong, re-measured

Three independent statements put `JBx_249165` on `pIY993` and `JBx_249567` on `pIY989`:

1. Yunus Supplementary Table S6 (`si/si1.docx` of
   `yunusPredictiveCRISPRmediatedGene2026`): `pIY993` / `pJET-J23119-sfGFP-dCas9 handle
   and terminator` / `JBx_249165`, and `pIY989` /
   `pRSF1010-Gm-NagR-pNagAa-dCas9-thrLABC-sfGFP` / `JBx_249567`.
2. The Yunus Methods, same key, `paper.md` sha256
   `32ab4cd3753a930c6ad983809e7083a06159b7b0feb6b5252ace180273bbe563`:
   "Hybridized oligo was digested with BsaI (New England Biolabs) and ligated to PaqCI-digested pIY993 plasmid (JBx_249165). The resulting plasmid was digested with BsaI and cloned into pIY989 plasmid (JBx_249567)."
3. The JBEI public registry that the Carruthers data-availability statement itself names.
   Its public folder "Yunus et al. 2024" (id 855) was read with no credential from
   `https://public-registry.jbei.org/rest/folders/855/entries?limit=200` and the complete
   listing was saved; re-measured on the saved JSON (sha256
   `7e1bab001b29bca3fa90e0ce2b9795745ff2a250ac6d5e47f8fbb3c02473443e`): 138 entries, 138
   distinct part ids, of which 71 are named `JBEI-<accession>`.

   | part id | name | summary |
   |---|---|---|
   | `JPUB_024312` | `JBEI-249165` | `pJET-Carb-J23119-sfGFP-sgRNA` |
   | `JPUB_024313` | `pIY993` | `pJET-Carb-J23119-sfGFP-sgRNA` |
   | `JPUB_024314` | `JBEI-249567` | `pRSF1010-Gm-NagR-pNagAa-dCas9-thrLABC-sfGFP` |
   | `JPUB_024315` | `pIY989` | `pRSF1010-Gm-NagR-pNagAa-dCas9-thrLABC-sfGFP` |

   The summaries decide it without the pairing argument: accession 249165's own entry
   describes a pJET-Carb sgRNA cloning vector, not the pRSF1010 dCas9 destination vector.
   The twin-deposit pattern corroborates it, and re-measured on the same bytes 67 of the
   71 accession-named entries have a `pIY*` twin at part id + 1 with a character-identical
   summary; the 4 that do not (`JPUB_024326`, `JPUB_024333`, `JPUB_024402`, `JPUB_024437`)
   are each followed by another accession-named entry with a different summary, so their
   lab-named twin was not deposited rather than contradicting the pattern.

Against that, one Carruthers cell. It is corrected, and it is kept.

### The released cell is kept, not erased

`Dcas9Vector` now carries `released_accession` beside `accession`: the first is
Supplementary Table 3's cell verbatim, the second is what the record stores. They differ
for `pIY989` alone. Both are printed in `preprocess/dcas9_vector.csv` (new column
`dcas9_vector_released_accession`), in the per-culture `preprocess/pass_filter.csv` and
`preprocess/strain_cycles.csv`, and in the two data cards. The substitution itself is one
pinned entry, `DCAS9_VECTOR_ACCESSION_CORRECTIONS = {("pIY989", "JBx_249165"):
"JBx_249567"}`, keyed on the plasmid name AND the released accession together, so it
applies only to the exact cell it was proven against.

### The verifier states the correction instead of tolerating it

`_dcas9_vector_check` previously required every stored `(name, accession)` pair to be one
the released tables carry, which the corrected pair is not. It was not loosened. It gained
a fourth statement, which re-reads Supplementary Table 3 from the pinned workbook and:

- pins each vector's `released_accession` to that plasmid's own released row (one row
  exactly, same accession), so the "released" side of the comparison is the bytes and not
  a value the loader carried in;
- requires every stored accession to be either that released cell or the single pinned
  substitution of it, so a store holding some third accession FAILS;
- compares the substitutions actually applied with the pinned ones, so applying the
  correction to a second plasmid, or dropping it, also fails;
- states the result in the verdict message and in `details`
  (`accession_corrections_applied`, `accession_corrections_expected`,
  `accession_correction_signoff`): `1 released accession(s) corrected on 1 plasmid(s),
  expected 1: pIY989 released JBx_249165 (superseded), stored JBx_249567 -- owner,
  2026-12-20: "anything proven wrong needs to be corrected. I do want to update."`

So a reader of the verdict sees which released cell was corrected, under what
authorization, and that the correction is exactly one accession on exactly one plasmid.

### Scope

`torchcell/datamodels/schema.py` is untouched: no field is added, removed or loosened,
and `effector_vector_accession`'s own description still quotes Supplementary Table 3's
released cell, which is a true statement about the release. No new schema-change record
was written either; the field addition's record
(`database/schema_changes/2026-12-19-crispr-construct-effector-vector.json`) already
carries `rebuild_scope: full_kg_rebuild` and the PR already carries `schema-breaking`, and
that rebuild is what this value change needs.

## 2026.12.21 - The pre-repair vector's map is deposited, and the repair is measured

The repair had been two plasmid names and a sourced sentence. It is now a 45 base
substitution at a stated coordinate, because the owner retrieved the vector's own map.

### The deposit

`data/registry/JPUB_024314.gb`, sha256
`835a5e289ed25ac14fdd6410c30020744d5d6ac2a8185606169127de8fdaf618`, 26,805 bytes,
recorded as `manual_browser` with its recipe, its depositor and the owner's licensing
clearance, verbatim: "the urls do have source . licensing... these are open access just
behind login so it is fine."

**Which entry carries the sequence is the non-obvious part.** Searching the registry for
`pIY989` returns only `JPUB_024315`, whose Data column reads "no sample, no sequence".
Every plasmid in public folder 855 is deposited twice, under its lab name and under its
accession, and the sequence sits on the accession-named twin. Measured on the saved
folder listing, of the 71 accession-named entries exactly two report `hasSequence: true`,
and they are `JPUB_024314` (pIY989) and `JPUB_024312` (pIY993). This retires the earlier
statement in this note that both deposits report `hasSequence: false`.

Access is metadata-only without a login: `/rest/folders/855/entries` answers 200, while
`/rest/parts/24314`, its sequence routes and the GenBank variants all answer 403. A sweep
of the 290 public folders also tripped a throttle, after which previously-readable
folders answered 403; do not re-run such a sweep.

### What the map says

11,329 bp circular, 46 features, with RSF1010 RepA / RepB / oriV, GmR (aacC1), nagR,
pnagAa, dCas9, the thrLABC terminator and sfGFP in the released part order, so it is
`pRSF1010-Gm-NagR-pNagAa-dCas9-thrLABC-sfGFP` part for part.

It carries **two identical copies of `Neutral Linker 1`**, at 3821..3865 and 4745..4789,
each between the same `GGCTCG` suffix and `GTCC` prefix. The 55 bp unit occurs exactly
twice and nowhere else, which is the redundancy the DBTL3 repair removed.

### L1 is Yunus' linker 1, measured, and L7 with it

Yunus' Supplementary Note 2 gives each linker as an oligo pair. Dropping `1S_L`'s 4 nt
`CTCG` overhang and appending `1P_A`'s 12 nt adapter gives
`TTACTTACGACACTCCGAGACAGTCAGAGGGTATTTATTGAACTA`, byte-identical to the map at both
sites. **That retires the hypothesis** recorded above, which rested on the L-number
alone. The same construction on `7S_L` / `7P_A` gives
`AACTTTTACGGGTGCCGACTCACTATTACAGACTTACTACAATCT`, cross-checked against the reverse
complement of `7P_L` and absent from pIY989, as a replacement part must be.

The repaired vector therefore derives as 45 bases for 45 at one site: same 11,329 bp, one
L1 copy left, the repeat destroyed, every base outside the edit identical.
`derived_dbtl3_6_vector_sequence()` computes it and the docstring states what it is. It
is a RECONSTRUCTION, and the reason is stated no more strongly than it was measured. A
registry search for `273384` returns no exact match, only near-misses such as
`JBEI-273084` (owner, 2026-12-21). That rules out an **accession-named** deposit and
nothing more: four plasmids in folder 855 carry a lab-named deposit with no accession
twin, exactly as pIY989 does, so `pDBTL3-6_Vector` may be deposited under a name. The
by-name searches (`DBTL3`, `pDBTL3`, `DBTL3-6`, covering all three released spellings)
are outstanding. Until released bytes are in our files the derived sequence is never
stored as released nor given a pin standing for the authors' plasmid, and it is
superseded the moment that map is found.

### Two things labeled rather than asserted

**Which copy was replaced is an inference.** The repaired name
`pRSF1010-Gm-L7-NagR-pNagAa-dCas9-thrLABC-sfGFP` places L7 between Gm and NagR, which is
the 4745..4789 copy, the one lying between GmR (complement 3984..4517) and nagR
(complement 4943..5848). Neither released name enumerates linkers exhaustively, pIY989's
naming none at all, so whether the first copy survived the repair is stated nowhere and
is not assumed. Carried as `DCAS9_VECTOR_REPAIRED_SITE`.

**The SI misplaces the repeat.** It calls the failure mode "homologous linkers that
flanked dCas9", but the two identical copies bracket GmR, with dCas9 at 6022..10128. The
repeat is real and unique; its position is not what that sentence says. Carried as
`DCAS9_VECTOR_L1_POSITION_DISCREPANCY`.

### Scope

No stored value changed and no schema field was added. The deposit adds one file to the
mirror manifest and the loader gains constants, three functions and five tests. The
typed-lineage proposal that would put this on the record is
[[plan.torchcell-effector-vector-lineage.2026.12.21]], which is not implemented.
