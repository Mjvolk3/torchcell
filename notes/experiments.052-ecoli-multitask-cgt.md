---
id: evawfesz5uyt7uas5vfhpyi
title: 052 Ecoli Multitask Cgt
desc: ''
updated: 1798582282929
created: 1798582282929
---

## 2026.12.29 - Design: the E. coli Analog of the Betaxanthin Program

Owner request, 2026-12-28: an E. coli CGT plus metabolic model on a larger queried dataset, so a colleague can assess multimodal, multitask training; everything the yeast betaxanthin program has (node embeddings, STRING graphs, GEM, media); a Nature Biotechnology style report with a contents page, published to Zotero for review before handover.

### Decisions (recommendations, pending owner review of the report)

- Number and name: `052-ecoli-multitask-cgt`. Cell structure comes from experiment 051 (PR 1613), whose commit is cherry-picked as the first commit of this branch.
- Target: one feature of the Rapp 2026 CRISPRi metabolome, succinate (`succ`, `EX_succ_e` in iML1515), with tyrosine and pantothenate as sibling targets. The 1,515 knockdown strains are the iML1515 gene set.
- Query, nine dataset blocks over two perturbation layers on the same genes:
  - CRISPRi, MG1655 pin, M9 glucose: `MetabolomeRapp2026Dataset`, `GrowthAucRapp2026Dataset`, `TargetedMetabolomeRapp2026Dataset`, `CrispriGeneFitnessWang2018Dataset`.
  - Keio deletion, BW25113 pin: `MetabolomeFuhrer2017Dataset`, `GrowthRateCampos2018Dataset`, `MorphologyCampos2018Dataset`, `GrowthYieldBaba2006Dataset`, `GeneEssentialityBaba2006Dataset`.
- Single-gene records only (plus each dataset's own reference). Released identifiers are admitted and resolved to MG1655 b-numbers at read time through the ECK crosswalk; refusals are reported, nothing is dropped at load.
- Objectives carried over from the betaxanthin program: (1) target gain over the target-only row, (2) share of sick or dead strains among nominations, always scored, (3) no co-label gets worse than in its matched control.
- Proposed dataset addition: Kim 2013 (`10.1016/j.ymben.2013.03.004`), 472 Keio deletions with five secreted products in mM. Not loaded.

Research reports of 2026-12-28 (betaxanthin program, E. coli inventory, 051 infrastructure, target scouting, media and GEM) were written to the session scratchpad and are summarized in the notes-tex document `notes-tex/multimodal/052-ecoli-multitask-cgt/`.

## 2026.12.29 - Query and Census

The nine blocks are now ONE generated Cypher query, run read-only against the served
store under slurm. Everything below is measured: KG 5.0, release `2026.12.18-b3a3745c`,
`bolt://localhost:7687` on gilahyper, slurm job 13403, finished 2026-12-29T16:27:22-0600.
The query streamed 60,624 records carrying 10.52 GB of `serialized_data` in 137.6 s.

Generator `experiments/052-ecoli-multitask-cgt/scripts/generate_052_cql.py`, query
`experiments/052-ecoli-multitask-cgt/queries/ecoli_multitask_052.cql`, census
`experiments/052-ecoli-multitask-cgt/scripts/query_census_052.py`.

### What the served graph holds, and the clause it dictated

Exploratory read-only COUNT queries over the nine blocks, before any query was written:

- Each block carries exactly ONE perturbation type, and all three types in use are
  gene-level: `crispr_interference` (the four CRISPRi blocks), `deletion_strain`
  (Campos growth, Campos morphology, Baba yield), `released_identifier` (Fuhrer,
  Baba essentiality). There is no cassette, allele or pathway perturbation to pass
  through, which is what the yeast 046 clause spent most of its length on.
- Five blocks carry zero-perturbation records, the wild-type or control strains measured
  beside the library: Campos growth 240, Campos morphology 240, Fuhrer 96, Rapp
  metabolome 30, Rapp targeted 5. They are kept and counted as their own class.
- Two blocks carry multi-perturbation records: Wang 2018 gene fitness 85 records over 2
  to 8 knockdowns, Fuhrer 2017 111 records over 2 to 3 deletions. They are excluded.

The clause is therefore: at most one perturbation, and every perturbation of a gene-level
type. No gene set is tested inside the query, so the query takes no parameters; resolution
to an MG1655 b-number is a read-time step in the census.

### The census

| block | layer | served | returned | single gene | wild type | genes | unresolved names | in iML1515 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Rapp 2026 metabolome | CRISPRi | 3,024 | 3,024 | 2,994 | 30 | 1,495 | 2 | 1,495 |
| Rapp 2026 growth AUC | CRISPRi | 1,515 | 1,515 | 1,515 | 0 | 1,513 | 2 | 1,513 |
| Rapp 2026 targeted | CRISPRi | 482 | 482 | 477 | 5 | 406 | 1 | 406 |
| Wang 2018 fitness | CRISPRi | 20,158 | 20,073 | 20,073 | 0 | 4,113 | 2 | 1,510 |
| Fuhrer 2017 metabolome | Keio | 11,570 | 11,459 | 11,363 | 96 | 3,623 | 162 | 1,344 |
| Campos 2018 growth | Keio | 4,024 | 4,024 | 3,784 | 240 | 3,584 | 136 | 1,328 |
| Campos 2018 morphology | Keio | 4,024 | 4,024 | 3,784 | 240 | 3,584 | 136 | 1,328 |
| Baba 2006 yield | Keio | 11,735 | 11,735 | 11,735 | 0 | 3,758 | 150 | 1,386 |
| Baba 2006 essentiality | Keio | 4,288 | 4,288 | 4,288 | 0 | 4,003 | 279 | 1,505 |
| union | | 60,820 | 60,624 | 60,013 | 611 | 4,190 | 568 distinct | 1,513 |

196 of 60,820 served records are excluded, all for the same reason: two or more
gene-level perturbations. Nothing is excluded for a non-gene-level perturbation type.

Gene axis: 4,190 distinct b-numbers, 4,112 of the 4,290 protein-coding MG1655 gene
tokens, and ALL 1,513 iML1515 GPR genes that are MG1655 loci (the model's other three
GPR ids, `s0001`, `b2092` and `b4104`, are not loci of the pinned assembly). By layer,
3,984 genes are measured in both layers, 132 in the CRISPRi layer only and 74 in the Keio
layer only. By label sets held: 2,231 genes have 6, 980 have 8, 306 have all 9, and 172
have exactly 1.

The target feature is present: `succ[M-H]-` is one of the 1,321 FI-MS names of the Rapp
2026 metabolome block. The label widths measured over the whole return are Rapp
metabolome 1,321 (dense on every record), Fuhrer 7,534 (dense), Campos morphology 9 to 15
of 15 names, Rapp targeted 1 to 5 of 340, and 1 for the four scalar blocks.

### Pitfalls

- **The served perturbation node carries no `host_genome` on the schema object.** The
  node property exists in the graph, but the record's own perturbation carries
  `gene_namespace`. Resolution is by that field.
- **The Baba 2006 arms disagree with each other on namespace.**
  `GrowthYieldBaba2006Dataset` has a BW25113 `genome_reference` and stores b-numbers
  under `ecoli_k12_mg1655_bnumber`; `GeneEssentialityBaba2006Dataset`, from the same
  paper, stores JW numbers under `ecoli_k12_bw25113_locus_tag`. A per-layer resolution
  rule would mis-route half of one paper. The census routes per perturbation.
- **`MorphologyCampos2018Dataset` sits on `BacterialMorphologyPhenotype`**, not
  `MorphologyPhenotype`. Its `graph_level` is `global`, not `morphology`.
- **The references are the bulk of the pull.** The Fuhrer reference serializes to 456 KB
  because it carries the full media provenance, which is 5.3 GB over 11,570 records.
  Validating one reference per distinct payload instead of once per record is what brings
  the run to 137.6 s. The raw pull is streamed, not stored: what is cached under
  `$DATA_ROOT/data/torchcell/experiments/052-ecoli-multitask-cgt/query_pull_052.jsonl`
  is the 14 MB per-record digest, which `--from-cache` rebuilds the results from.
- **568 stored identifiers do not resolve to a b-number, and none of them are dropped
  from the record.** By reason: 686 (dataset, name) pairs are `non_gene_feature`, a
  feature the annotation holds but does not type as a gene; 178 are `retired`, absent
  from the annotation; 6 have no one-to-one ECK pair between the two K-12 annotations.
  This is the genome-is-a-separate-layer rule: the loader stored what the source
  released, and only the MG1655 token axis cannot name them.

### Figures

Records returned per block, single-gene against wild type, by layer:

![](./assets/images/052-ecoli-multitask-cgt/query_records_per_dataset.svg)

The 9 x 9 gene-overlap matrix of the nine label sets:

![](./assets/images/052-ecoli-multitask-cgt/label_set_overlap.svg)

Genes by how many of the nine label sets hold them, stacked by layer:

![](./assets/images/052-ecoli-multitask-cgt/genes_by_label_sets.svg)

Figures are written by
`experiments/052-ecoli-multitask-cgt/scripts/plot_query_census_052.py`; the LaTeX table
bodies in `notes-tex/multimodal/052-ecoli-multitask-cgt/tables/` by
`experiments/052-ecoli-multitask-cgt/scripts/report_tables_query_052.py`.

## 2026.12.29 - Cell Structure

The E. coli cell structure a colleague gets with one import: the MG1655 gene index, the
six STRING v12.5 evidence channels, iML1515 with its gene-reaction-metabolite bipartite
graph, and any of the eight sequence embeddings experiment 050 wrote. Entry point
`load_cell_structure()` in
`experiments/052-ecoli-multitask-cgt/scripts/ecoli_cell_structure_052.py`, which imports
experiment 051's `build_cell_graph` rather than copying it. Every number below is read
from `experiments/052-ecoli-multitask-cgt/results/cell_structure_052.json`, written by
that script on 2026-12-29.

### Genome and the gene index

- Gene tokens: **4,290 protein-coding loci** of 4,506 in `ecoli_K12_MG1655_ASM584v2`.
  The 216 loci with no protein are not tokens, because no protein or CDS encoder reads them.
- Keio counterpart `ecoli_K12_BW25113_ASM75055v1`: 4,303 loci, 4,131 protein-coding.
- ECK crosswalk: **4,423 one-to-one pairs** over 4,435 shared ECK synonyms;
  192 synonyms are MG1655-only and 16 BW25113-only.

### STRING v12.5, taxon 511145

Mirror `/scratch/projects/torchcell-scratch/torchcell-string/v12.5/511145`, score strictly above 0, so every nonzero channel
score is kept and carried as the edge weight. All three pinned files match their sha256
pins; the graph build raises rather than accepting other bytes.

| channel | nodes | edges | mean degree | median degree | isolated tokens |
|---|--:|--:|--:|--:|--:|
| co-expression | 4,068 | 186,838 | 91.86 | 63 | 222 |
| co-occurrence | 3,474 | 192,321 | 110.72 | 101 | 816 |
| database | 2,123 | 35,915 | 33.83 | 12 | 2,167 |
| experimental | 3,231 | 51,725 | 32.02 | 10 | 1,059 |
| fusion | 2,280 | 5,090 | 4.46 | 3 | 2,010 |
| neighborhood | 4,091 | 145,736 | 71.25 | 41 | 199 |
| union of the six | 4,128 | 407,201 | 197.29 | 181 | 162 |

The union is one connected component of 4,128 nodes. Edge sets overlap little:
the largest pairwise Jaccard is 0.29 (co-expression with neighborhood) and the
smallest is 0.01 (co-occurrence with fusion).

### iML1515

`/scratch/projects/torchcell-scratch/torchcell-gems/iML1515/iML1515.json`, sha256 `b0f9199f048779bb...`, matching the pin in
`torchcell/metabolism/ecoli_gem.py`; source BiGG Models, `https://bigg.ucsd.edu/static/models/iML1515.json`.

- 2,712 reactions, 1,877 metabolites, 1,516 GPR genes, 3 compartments (c cytosol, e extracellular space, p periplasm).
- 331 exchange reactions (337 boundary reactions in all); growth reaction `BIOMASS_Ec_iML1515_core_75p37M`.
- 2,266 of 2,712 reactions carry a GPR. Genes per reaction: median 1, mean 2.04, max 17.
  Reactions per gene: median 1, mean 3.05, max 285. 40 subsystems.
- 1,513 of 1,516 GPR genes are gene tokens; the three that are not are `b2092`, `b4104`, `s0001` (`s0001` is BiGG's placeholder for a spontaneous reaction).
- Metabolism therefore reaches 0.353 of the gene index and 0.367 of the STRING-union nodes.
- Bipartite graph: 5,918 reaction nodes (one per catalytic unit and direction), 1,877 metabolite nodes, 19,356 edges. Stoichiometric matrix 1,877 by 2,712.

### Node embeddings

| embedding | checkpoint | width | tokens covered | coverage |
|---|---|--:|--:|--:|
| `nt_v1_2500m` | InstaDeepAI/nucleotide-transformer-2.5b-multi-species | 2,560 | 4,290 | 1.000 |
| `genslm_250m` | genslm_250M_patric | 1,840 | 4,290 | 1.000 |
| `esm2` | facebook/esm2_t33_650M_UR50D | 1,280 | 4,290 | 1.000 |
| `prot_t5` | Rostlab/prot_t5_xl_uniref50 | 1,024 | 4,290 | 1.000 |
| `nt_v2_500m` | InstaDeepAI/nucleotide-transformer-v2-500m-multi-species | 1,024 | 4,290 | 1.000 |
| `calm` | CaLM (codon language model) | 768 | 4,290 | 1.000 |
| `genslm_25m` | genslm_25M_patric | 512 | 4,290 | 1.000 |
| `codon_frequency` | none, counted here | 64 | 4,290 | 1.000 |

Every file covers the gene index exactly, so the choice of embedding changes the feature
width and nothing about which genes are modeled.

### Absent, stated rather than substituted

- **evo2**: no Evo 2 embedding: the evo2 package is not installed in the torchcell environment on GilaHyper, so no Evo 2 vector exists for either genome.
- **regulondb**: no RegulonDB loader, mirror or graph anywhere in the repository; the only regulatory bytes on disk are STRING's mirrored regulatory files, which no code parses.
- **string_regulatory_channel**: the four 511145 regulatory files are mirrored and hashed, and STRING_GRAPH_ASSETS reads only the three network files, so no regulatory graph is built.
- **ijo1366**: iJO1366 is not deposited in the GEM mirror; iML1515 is the only E. coli genome-scale model served.
- **go_graph**: no E. coli GO graph object: torchcell.graph holds the yeast SGD GO graph only. GO annotations per gene do exist on the genome.
- **thermodynamics**: no reaction free-energy table is sourced for iML1515, so the flux layer's thermodynamic term cannot be switched on.

### Figures

The six STRING channels: edges, covered tokens, degree distributions, and the Jaccard of
their edge sets.

![](./assets/images/052-ecoli-multitask-cgt/string_channels.svg)

The same six channels drawn over one fixed layout, tokens in locus-tag order, the
highest-scoring 1,500 edges of each. The share of chords spanning five loci or fewer is
in each panel title, which is what the neighborhood channel's near-empty disc means.

![](./assets/images/052-ecoli-multitask-cgt/string_networks.svg)

iML1515 by subsystem, the two GPR distributions, and how far metabolism reaches into the
gene index.

![](./assets/images/052-ecoli-multitask-cgt/gem_structure.svg)

The eight embeddings, by width and by coverage.

![](./assets/images/052-ecoli-multitask-cgt/embeddings_coverage.svg)

### Running it

```bash
PYTHONPATH=. python experiments/052-ecoli-multitask-cgt/scripts/ecoli_cell_structure_052.py
PYTHONPATH=. python experiments/052-ecoli-multitask-cgt/scripts/plot_cell_structure_052.py
PYTHONPATH=. python experiments/052-ecoli-multitask-cgt/scripts/report_tables_structure_052.py
PYTHONPATH=. python experiments/052-ecoli-multitask-cgt/scripts/example_load_cell_structure.py
```

The example prints the shapes a colleague needs: 4,290 gene tokens, gene features
(4,290, 1,792) from CaLM plus ProtT5, the co-expression `edge_index` (2, 191,128) which is
the 186,838 channel edges plus one self-loop per token, the stoichiometric matrix
(1,877, 2,712), and the ESM-2 matrix (4,290, 1,280) in gene-index order. Tables go to
`notes-tex/multimodal/052-ecoli-multitask-cgt/tables/` and the vector figures to
`notes-tex/multimodal/052-ecoli-multitask-cgt/figures/`.

## 2026.12.29 - Target, Media, and Proposed Additions

Three committed scripts under `experiments/052-ecoli-multitask-cgt/scripts/`, each
reading the built dev stores and writing to `results/`. Every number below comes from
one of those result files; nothing here is read off a paper unless the sentence says so.

```bash
PYTHONPATH=. python experiments/052-ecoli-multitask-cgt/scripts/target_reliability_052.py
PYTHONPATH=. python experiments/052-ecoli-multitask-cgt/scripts/media_exchange_052.py
PYTHONPATH=. python experiments/052-ecoli-multitask-cgt/scripts/kim2013_candidate_052.py
```

### Target choice: the design's succinate is a weak target, pantothenate is a strong one

`target_reliability_052.py` measures every feature of `MetabolomeRapp2026Dataset`:
1,321 features, 1,077 of them a single metabolite with a BiGG identifier, over 1,497
knockdown strains that each carry two biological replicates, plus 30 control extracts
that carry no perturbation and are excluded. The ranking statistic is the reliability of
the value a model trains on, which is the Spearman-Brown figure for a two-replicate
mean, `2r / (1 + r)` on the replicate Pearson; its square root is the highest Pearson any
model can reach against that mean.

The three features the design names rank 114, 80 and 2 of the 1,077 (and 38, 27 and 1
of the 272 that iML1515 can also secrete):

| Feature | Replicate r | Reliability | Ceiling | Range (SD log2) | Growth AUC r | Exchange |
|---|---|---|---|---|---|---|
| `succ[M-H]-` | 0.673 | 0.804 | 0.897 | 0.531 | 0.27 | `EX_succ_e` |
| `tyrL[M+H]+` | 0.698 | 0.822 | 0.907 | 0.314 | 0.14 | `EX_tyr__L_e` |
| `pntoR[M+H]+` | 0.868 | 0.929 | 0.964 | 0.576 | 0.30 | `EX_pnto__R_e` |

The best twelve are in `tables/target_table.tex`. The top of the ranking is
`thmnp[M+H]+` (tetrahydromonapterin, reliability 0.938, range 1.214, no exchange
reaction), then `pntoR[M+H]+` (0.929), then `pacald[M+H]+` (phenylacetaldehyde, 0.925,
`EX_pacald_e`). For comparison, betaxanthin in the yeast program sits at reliability
0.844.

What the numbers say about the design's working choice. Succinate is measured about as
reliably as the median good feature and no better: its two-replicate mean caps a model
at Pearson 0.897, against 0.964 for pantothenate, and its dynamic range is smaller.
Nothing here is a reason to drop it, because it is the one target of the three with a
textbook production literature and an unambiguous exchange reaction, but a target chosen
on measurement quality alone would be `pntoR[M+H]+`, which is better on every column
except the exchange's modeling interest, or `thmnp[M+H]+`, which has no exchange at all
and so cannot be a flux-balance target.

No feature is a growth proxy. The largest correlation with the growth AUC over the same
strains, among the twelve best, is 0.32 (`gua[M+H]+`); succinate is 0.27 and tyrosine
0.14, so the metabolome head is not predicting fitness in disguise.

Agreement with the targeted LC-MS/MS platform is not measurable here, and that is a
finding rather than an omission: the targeted store releases only the strains whose
accumulation it called, so the largest overlap of any feature with the FI-MS platform is
65 (strain, feature) pairs, 339 features have any overlap at all, and the three named
features have none. A cross-platform check needs the targeted release's own strain list,
not this one.

Graph homophily, against a label-permutation null over the same six STRING channels
(the graph fixed, the labels permuted, 200 permutations, seed 0): the labels are weakly
but repeatably clustered on the co-occurrence and co-expression channels.
`tyrL[M+H]+` is the strongest of the three named (co-occurrence rho 0.136, z 3.99,
p 0.000; co-expression 0.120, z 3.50), `succ[M-H]-` next (0.102, z 2.97; 0.086,
z 2.64), `pntoR[M+H]+` weakest (0.074, z 2.66). The strongest feature measured is
`gua[M+H]+`, significant on all six channels (co-expression 0.168, z 5.56;
neighborhood 0.157, z 4.63). Hypothesis (untested): a target with higher homophily is
the one a message-passing model can exploit, so `tyrL` and `gua` would gain more from
the graph than `pntoR` would. Nothing here measures model gain.

![](./assets/images/052-ecoli-multitask-cgt/target_candidates.svg)

### Media as iML1515 exchange bounds

`media_exchange_052.py` reads the environment of all nine datasets out of their stores
and refuses an environment it has no mapping for, rather than guessing one. The nine
distinct media become nine sets of exchange bounds, written per component to
`media_exchange_052.csv` with the stored concentration, the BiGG metabolite, the
proposed lower bound, and whether the basis is the stored recipe or an assumption, with
the assumption named in the row.

Wild-type growth on iML1515 with glpk, and what each medium does to the deletion screen
over all 1,516 model genes:

| Medium id | Datasets | WT growth (1/h) | Dead (< 1e-6) | Sick (< half WT) |
|---|---|---|---|---|
| RAPP_M9_GLUCOSE | Rapp metabolome, growth AUC, targeted | 0.8218 | 187 | 195 |
| FUHRER_M9_GLUCOSE_CASEIN | Fuhrer metabolome | 1.0487 | 147 | 155 |
| CAMPOS_M9_CASAMINO_GLUCOSE | Campos growth rate, morphology | 1.0487 | 156 | 164 |
| BABA_MOPS_GLUCOSE | Baba growth yield | 0.8218 | 196 | 204 |
| WANG_MOPS_GLUCOSE | Wang CRISPRi fitness | 0.8218 | 196 | 204 |
| WANG_MOPS_CASAMINO_GLUCOSE | Wang CRISPRi fitness | 1.0488 | 156 | 164 |
| BABA_LB_LENNOX | Baba growth yield | 0.8023 | 106 | 117 |
| BABA_LB_LENNOX_AGAR | Baba essentiality | 0.8023 | 106 | 117 |
| WANG_LB_MILLER | Wang CRISPRi fitness | 0.8023 | 106 | 117 |

Three things in that table are worth stating plainly. Rapp's M9 kills nine fewer genes
than Baba's MOPS at the same carbon bound and the same wild-type growth; the two bound
sets differ in exactly three exchanges, Rapp opening thiamine and ferric iron where MOPS
opens ferrous iron. Hypothesis (untested): the thiamine supply is what spares those
nine, since it bypasses the biosynthetic route; the iron form would be the alternative
explanation and neither was measured separately. A hydrolysate, whether casein or
casamino acids, both raises growth by a quarter and rescues 40 deletions (187 dead
against 147, and 196 against 156). The three rich media are the softest screen in the
set, 106 dead against 196, which is the modeling-relevant fact: the same gene is
essential in one dataset's medium and not in another's.

Assumptions, all labeled in the CSV and none of them stored values. A recipe's g/L is a
concentration and an exchange bound is a rate, so the carbon bound (10 mmol/gDW/h) and
the oxygen bound (20) are assumed. Four of the nine stored recipes name no magnesium,
calcium, potassium, phosphate, ammonium or trace metals; rather than assume a standard
mineral list, the script MEASURES which exchanges of the model's shipped medium the
model cannot grow without, one closure at a time, and opens only those: 14 exchanges,
`EX_ca2_e`, `EX_cl_e`, `EX_cobalt2_e`, `EX_cu2_e`, `EX_fe3_e`, `EX_k_e`, `EX_mg2_e`,
`EX_mn2_e`, `EX_mobd_e`, `EX_nh4_e`, `EX_ni2_e`, `EX_pi_e`, `EX_so4_e`, `EX_zn2_e`.
An undefined hydrolysate is stood in for by free amino acids at 1.0 (tryptone, yeast
extract) or 0.5 (casamino acids) mmol/gDW/h each. In the three LB media that stand-in IS
the entire carbon supply, so their growth rate follows the assumption rather than the
data and should not be read as a prediction. MOPS, tricine and boric acid have no
iML1515 exchange and are reported as not representable rather than dropped silently.

Secretion, from a parsimonious optimum at maximum growth: aerobically every medium
secretes acetate and no succinate (2.26 mmol/gDW/h on Rapp M9, 13.48 with a
hydrolysate); anaerobically the mixed-acid profile appears, with formate 18.23, acetate
8.83, ethanol 8.75 and succinate 0.05 on Rapp M9. Anaerobic growth is zero on both MOPS
media and 0.158 on Rapp M9, the same three-exchange difference as above and the same
two candidate explanations.

The per-deletion flux-balance baseline for the target DID run, on RAPP_M9_GLUCOSE, 1,516
genes in 26 s: knock the gene out, maximize biomass, hold biomass at 90 percent of that
optimum, maximize `EX_succ_e`. The wild type reaches 2.706 mmol/gDW/h under that
constraint. Of the 1,329 deletions that keep at least a tenth of wild-type growth, 74
beat the wild type, led by `b0429`-`b0432` (cyoABCD, 3.91 at 81 percent of wild-type
growth) and `b0722`-`b0724` (sdhCDAB, 3.26 at 95 percent). The maximum over all genes,
17.137, belongs to dead deletions whose zero biomass floor frees the whole carbon
charge, which is a property of the constraint and not a production prediction; the
growth each gene retains is in the same row of
`results/succinate_fba_baseline_052.csv`.

One operational note for whoever reruns it. The whole script is about two minutes, the
deletion screen 7 to 11 seconds a medium, on an idle machine. Of eight runs today, five
behaved that way and three stalled inside one medium's warm-started screen for minutes
at a time, all three while the machine sat at load 70 with four training jobs on it. The
numbers that come out are the same either way; what varies is how long GLPK's simplex
takes to reach them, so rerun it on a quiet machine rather than reaching for presolve,
which rebuilds the basis for every one of the 13,644 solves and is far slower still.

![](./assets/images/052-ecoli-multitask-cgt/media_fba.svg)

### Kim 2013 as a proposed addition, measured from the release

`kim2013_candidate_052.py` is a candidate assessment, not a loader: it writes no store,
emits no record and touches no schema. It reads the four released supplements from
`$DATA_ROOT/data/torchcell/experiments/052-ecoli-multitask-cgt/kim2013_candidate/`,
whose `retrieval.json` records the Elsevier CDN URL
(`https://ars.els-cdn.com/content/image/1-s2.0-S1096717613000359-mmc1.xlsx`), the
sha256, the size and the retrieval date, and it raises on a hash mismatch rather than
reading on.

Supplementary Table 1 holds 472 JW single-gene deletions plus the BW25113 parent, with
five products in mM and OD600 at 24 h:

| Product | Wild type | Minimum | Median | Maximum | Fold | SD log2 | r with OD600 | Exchange |
|---|---|---|---|---|---|---|---|---|
| lactate | 13.95 | 0.86 | 12.93 | 88.48 | 102.3 | 0.432 | -0.330 | `EX_lac__D_e` |
| succinate | 10.05 | 0.59 | 8.21 | 16.54 | 28.1 | 0.381 | 0.169 | `EX_succ_e` |
| acetate | 37.00 | 1.13 | 39.53 | 44.80 | 39.6 | 0.388 | 0.512 | `EX_ac_e` |
| formate | 61.40 | 0.00 | 77.65 | 91.83 | 28.5 | 0.371 | 0.482 | `EX_for_e` |
| ethanol | 34.91 | 0.00 | 30.36 | 41.98 | 16.9 | 0.236 | 0.223 | `EX_etoh_e` |

Lactate is the production-relevant column: a 102-fold spread over the library, and the
only product that moves AGAINST growth (r -0.330), so a model fitting it is not fitting
biomass. Acetate and formate are the growth-correlated ones (0.512, 0.482).

The carbon balance closes. Taking the paper's own charge, quoted as "D-glucose = 9 g
(final 50 mM)", and assuming it is fully consumed, which the release supports by
reporting residual glucose as not detected in 469 of 472 strains, recovery is 0.959
plus or minus 0.043, with 450 of 472 strains between 0.90 and 1.20. Yeast extract at
5 g/L is a second carbon source the denominator ignores, so the slight shortfall is
expected rather than alarming.

The screen joins the 052 gene set almost completely: of the 472 b-numbers, 469 are in
the MG1655 annotation, 465 are in the Fuhrer metabolome store, 469 in the Wang CRISPRi
store, 472 in both Baba stores, 457 of the 470 that have a BW25113 locus tag in each
Campos store, 325 in the Rapp growth AUC store and 321 in the Rapp metabolome. 325 of
the 472 carry a gene-protein-reaction rule in iML1515. Replication: n = 1 per strain for
this screen, which the paper states, "All of the constructed mutant cells were grown in
triplicate for metabolite analyses and other assays, with the exceptions of the primary
fermentations of the 472 mutant strains."

The other proposals, and how far each one is actually evidenced, are in
`tables/dataset_additions_table.tex`, whose state column separates measured here, read
from a file this report can point at, and unverified. Measured here: Kim 2013 above, and
Fuhrer 2017's Table EV1A, which releases a growth rate for 4,319 strains with a standard
deviation for 3,995 of them in bytes the raw mirror already holds. Read from a file:
Rapp Table S2's 4,545 strain cultures, blocked on one schema decision; Anglada-Girotto
2022's 352 essential genes; Mateus 2020's 121 mutants by 2 replicates by 10
temperatures. Unverified, meaning nobody has opened the release: Kadoya 2017 and
Dokwal 2026.

![](./assets/images/052-ecoli-multitask-cgt/kim2013_candidate.svg)

## 2026.12.29 - Report Published, Target Changed to Pantothenate

- The measured ranking (`results/target_reliability_052.json`) puts `pntoR[M+H]+` first among the 272 features with an iML1515 exchange reaction (reliability 0.929) and `succ[M-H]-` 114th of 1,077 (0.804). The report takes pantothenate as the target and keeps succinate and tyrosine as sibling targets. This supersedes the target line of the design section above and waits on owner review.
- Report: `notes-tex/multimodal/052-ecoli-multitask-cgt/`, 16 pages, published to Zotero as item `8E6T8HC8` (collection `torchcell/notes-tex/multimodal/052-ecoli-multitask-cgt`), built from commit `b15d43738`.
- Not built yet: the training store from the query, the multi-head trainer, the five inductive folds. Nothing is trained and nothing is queued.
- The captions of the target, media, media-exchange and additions tables are written by their generating scripts and have not had the prose pass the section text had.

## 2026.12.30 - Round r01 Run, Report Updated, Round r02 Queued

- Round r01 (75 runs, jobs 13418 to 13492) finished. No arm predicts the target below the train mean; results in [[experiments.052-ecoli-multitask-cgt.campaigns.2026-12-29-r01-arm-ladder]].
- r01 ran with the STRING regularization at zero. Round r02 (120 runs, jobs 13494 to 13613) switches it on at a fixed 9,300-step budget: [[experiments.052-ecoli-multitask-cgt.campaigns.2026-12-30-r02-string-regularization]].
- Per-dataset queries are in `experiments/052-ecoli-multitask-cgt/queries/datasets/` (nine files). The matching benchmark tasks and linear probes are in open PR #1695; the board export has not run, so nothing is on the website.
- The report gained Sec. 7 (round 1), the per-dataset query and task table in Sec. 4, and a revised abstract, design and handover. Tables from `analyze_r01_052.py` and `report_tables_tasks_052.py`.
- Deferred by the owner: benchmark subsets inside the task object.

## 2026.12.30 - Round r02 Finished

Round r02 (jobs 13494 to 13613, 120 runs, A2 and A6 at STRING regularization 0, 1e-5, 1e-4, 1e-3, 9,300 steps each) is analyzed in [[experiments.052-ecoli-multitask-cgt.campaigns.2026-12-30-r02-string-regularization]] and is Sec. 8 of the report. The target stays at the train mean at every lambda (lowest-epoch validation loss 1.035 to 1.055 against 1.043). In A6 the co-heads rise with lambda and at 1e-3 the window scores are above ridge on wang_fit (0.311 against 0.242), baba_yield, baba_ess (AUROC 0.917 against 0.901), camp_gr and camp_morph, with rapp_auc still below (0.272 against 0.313). The grid does not bracket the best lambda. Script: `experiments/052-ecoli-multitask-cgt/scripts/analyze_r02_052.py`.
