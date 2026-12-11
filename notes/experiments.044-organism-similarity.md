---
id: h020igg6cmph5asqgbaxiz4
title: 044 Organism Similarity
desc: ''
updated: 1792447862929
created: 1792447862929
---

## 2026.10.19 - Is there more genetic difference within yeast than within mammals?

Plan: [[experiments.044-organism-similarity.plan]]. Reused: the per-ORF nucleotide divergence
of the 1,011 isolates from [[experiments.018-natural-isolate-genomics]]. Every number below
cites the script that produced it and the result file it sits in
(`experiments/044-organism-similarity/results/`); `headline_numbers.json` is written by
`07_figures.py` from the other result files and holds every number in the tables.

### The answer

The claim holds for the GENUS and for the SUBPHYLUM, and at the protein level it also holds
within the species, against a single human genome. Measured, rung by rung:

- **Within *S. cerevisiae*.** Against S288C, an isolate's typical ORF is 99.72% identical at
  the protein level (median over the 1,011 isolates of each isolate's per-ORF median,
  `06_isolate_protein_identity.py`); averaging over ORFs instead, which charges every
  frameshifted or indel-bearing ORF in full, gives 98.04% (median over isolates, range
  95.55 to 99.94%). One human genome differs from the GRCh38 reference at 10,000 to 12,000
  peptide-altering sites (1000 Genomes 2015, a literature value, not computed here), 99.90
  to 99.91% identity over our 11.7 million-residue human proteome. The isolate per-ORF
  median divergence (0.28%) is about three times that human value (about 0.09%); the human
  count includes heterozygous sites at full weight and ours half-weights them, so the
  comparison is conservative toward human diversity. The two are still different
  measurements (one isolate genome vs a reference strain; one human genome vs a reference
  genome assembled from several donors), so the factor of three is a measured contrast
  between two differently built numbers, not a population diversity ratio.
- **Within *Saccharomyces*.** S288C/*S. paradoxus* AAI 92.1%, S288C/*S. eubayanus* 83.5%,
  *S. paradoxus*/*S. eubayanus* 84.2% (`03_mmseqs_rbh.py`). Human/mouse is 83.7% and
  human/macaque 95.3%, so the genus spans macaque-to-mouse distances: the sister species is
  farther from S288C than macaque is from human, and *S. eubayanus* sits at the human/mouse
  distance. This reproduces Peris et al. 2023's statement with our own data.
- **Within mammals.** 28 pairs, AAI 83.5 to 98.1% (median 84.3%, dominated by the 15
  primate-rodent pairs). Human/chimp 98.1% (median over RBHs 99.2%), human/chicken 72.1%.
- **Beyond the genus.** The 75 Saccharomycotina pairs have a median AAI of 47.4%, below every
  amniote pair we measured (human/chicken 72.1%). Above 60% are only SD108/CBS573 (99.6%),
  the *Lipomyces* pair (82.4%) and the *Zygosaccharomyces* pair (73.3%); the
  *Saccharomyces*-*Zygosaccharomyces*-*Kluyveromyces* pairs sit at 55 to 59%. Hypothesis (untested
  here; Aranguiz 2025, after Shen 2018): this places the subphylum at animal-kingdom
  breadth. We did not measure any non-amniote animal, so the comparison to the whole
  kingdom is not made from our data.

Plan hypothesis check: "the isolates will sit near human/chimp" holds on the mean-over-ORFs
statistic (98.04% vs 98.14%); on medians the isolates are closer to S288C (99.72%) than chimp
is to human (99.2%). "The genus will straddle human/mouse and beyond" holds (83.5 to 92.1%
around 83.7%). "The industrial yeasts will spread past human/chicken" holds (median 47.4%).

### Headline numbers

| Quantity | Value | Script | Result file |
|---|---|---|---|
| Isolate vs S288C protein identity, median over isolates of per-ORF median | 99.72% (n = 1,011 isolates, 6,005 ORFs each) | `06_isolate_protein_identity.py` | `isolate_protein_identity.parquet` |
| Same, median over isolates of mean over ORFs | 98.04% (range 95.55 to 99.94%) | `06_isolate_protein_identity.py` | `isolate_protein_identity.parquet` |
| Same, mean over equal-length (no indel) ORFs only, median over isolates | 99.58% | `06_isolate_protein_identity.py` | `isolate_protein_identity.parquet` |
| Isolate vs S288C nucleotide divergence (reused, not recomputed) | 0.42% SNP, 0.69% with indels | 018 `build_divergence_matrix.py` | 018 `per_strain_divergence_summary.parquet` |
| One human genome vs GRCh38, peptide-altering sites (literature) | 10,000 to 12,000, i.e. 99.90 to 99.91% identity | `00_literature_values.py` | `literature_values.json` |
| One human genome vs GRCh38, all sites (literature) | 4.1 to 5.0 million, i.e. 0.14 to 0.17% of 2.95 Gb | `00_literature_values.py` | `literature_values.json` |
| Human/chimp AAI (mean / median over RBHs) | 98.14 / 99.20% (n_rbh 18,461) | `03_mmseqs_rbh.py` | `pairwise_similarity.csv` |
| Human/macaque AAI | 95.29 / 96.90% (n_rbh 18,064) | `03_mmseqs_rbh.py` | `pairwise_similarity.csv` |
| Human/mouse AAI | 83.70 / 86.50% (n_rbh 16,925) | `03_mmseqs_rbh.py` | `pairwise_similarity.csv` |
| Human/chicken AAI | 72.12 / 73.60% (n_rbh 13,170) | `03_mmseqs_rbh.py` | `pairwise_similarity.csv` |
| S288C/*S. paradoxus* AAI | 92.15 / 93.20% (n_rbh 5,367) | `03_mmseqs_rbh.py` | `pairwise_similarity.csv` |
| S288C/*S. eubayanus* AAI | 83.55 / 84.70% (n_rbh 5,136) | `03_mmseqs_rbh.py` | `pairwise_similarity.csv` |
| SD108/CBS573 AAI | 99.56 / 99.80% (n_rbh 5,037, ortholog fraction 0.980) | `03_mmseqs_rbh.py` | `pairwise_similarity.csv` |
| S288C/*E. coli* AAI | 36.84%, ortholog fraction 0.091 (n_rbh 391) | `03_mmseqs_rbh.py` | `pairwise_similarity.csv` |
| Within *Saccharomyces* (3 pairs) | AAI median 84.19%, range 83.55 to 92.15% | `07_figures.py` | `headline_numbers.json` |
| Within mammals (28 pairs) | AAI median 84.26%, range 83.52 to 98.14% | `07_figures.py` | `headline_numbers.json` |
| Mammal vs chicken (8 pairs) | AAI median 72.13%, range 71.47 to 72.25% | `07_figures.py` | `headline_numbers.json` |
| Within Saccharomycotina (75 pairs, *Saccharomyces* pairs included) | AAI median 47.45%, range 45.98 to 99.56% | `07_figures.py` | `headline_numbers.json` |
| Within bacteria (45 pairs) | AAI median 40.52%, range 38.84 to 72.73% | `07_figures.py` | `headline_numbers.json` |
| Saccharomycotina vs bacteria (130 pairs) | AAI median 36.53%, range 35.09 to 38.17% | `07_figures.py` | `headline_numbers.json` |
| Single-copy OG AAI vs RBH AAI, 253 eukaryote pairs | Pearson r 0.998, median difference -1.66 points | `06_isolate_protein_identity.py` (scog), `07_figures.py` | `busco_aai.csv`, `headline_numbers.json` |
| EC coverage (proteins with any EC) | 17.6% (chimp) to 31.3% (*E. coli*) | `04_emapper.py` | `ec_coverage.csv` |

Note on the Saccharomycotina row: its range starts below the genus row only because the
genus row's three pairs are counted in the genus column of Fig 1, not here; the 75 pairs
above are every pair of Saccharomycotina species that are not both *Saccharomyces*.

### Sanity checks (03, printed by the script, job 5894)

| Pair | AAI mean (median) | Expected (brief) | Outcome |
|---|---|---|---|
| human/chimp | 98.14 (99.20) | about 99% | median matches; the mean is pulled down by RBH pairs whose longest isoforms differ |
| human/mouse | 83.70 (86.50) | about 85% | matches |
| S288C/*S. paradoxus* | 92.15 (93.20) | about 90% | matches |
| S288C/*E. coli* | 36.84, ortholog fraction 0.091 | well below 50%, small fraction | matches |

The human/chimp mean below 99% is a hypothesis-level explanation (untested): longest-isoform
choice differs between the two annotations for some genes, so an RBH pair compares
different isoforms and scores low identity over the aligned part. The single-copy OG AAI
gives the same 98.07%, so the RBH set is not the cause.

### Peris's BUSCO AAI: the single-copy OG proxy

compleasm could not be installed (its sepp dependency conflicts with the python 3.12 pin)
and the only resolvable busco was 4.0.beta1, so Peris et al. 2023's BUSCO-restricted AAI is
replaced by its PROXY: Eukaryota-level eggNOG OGs (`@2759` in the `eggNOG_OGs` column) that
hold exactly one protein in each member of the pair, identity from the same mmseqs2 hits.
For the labeled pairs (`busco_aai.csv`): human/chimp 98.07% (6,063 OGs), human/macaque
94.85%, human/mouse 80.92%, human/chicken 68.16%, S288C/*S. paradoxus* 92.09% (3,152 OGs),
S288C/*S. eubayanus* 83.64%, SD108/CBS573 99.59%. Over all 253 eukaryote pairs the two
definitions correlate at r = 0.998 and the proxy is 1.66 points lower at the median; among
the labeled pairs the gap ranges from under 0.1 point (the *Saccharomyces* pairs) to 4
points (human/chicken). The two definitions agree on every ordering the claim rests on.

### Organism manifest

`results/organisms.json` (`01_organisms.py` + `02_proteome_prep.py`, pydantic records in
`orgsim_manifest.py`): 34 organisms, 33 proteomes, one absent. Every protein FASTA and GFF is
sha256-pinned; NCBI assemblies came through `datasets` 18.39.0 (`datasets download genome
accession <acc> --include protein,gff3`), tier sets through `registry.resolve`. The
mmseqs2, eggNOG and tree runs below read SD108 from the release clone at commit 8ca6a106;
the manifest was then re-pinned to the tier set `pkudriavzevii_SD108_v1`
([[torchcell.sequence.genome.pkudriavzevii.sd108]]), whose `proteins.faa` and
`SD108_genome_v1.gff3` are byte-identical to the clone's (sha256 `8c3e0d46...` and
`1c3c658d...`), so no downstream number changed. Per-gene
reduction keeps the longest protein per GFF gene, keyed by NCBI GeneID, which matters for
GRCh38.p14: 1,239 human protein-coding GeneIDs are annotated twice (primary plus alt loci),
so keying by gene feature gave 21,287 human genes and keying by GeneID gives 20,076, the
NCBI protein-coding count.

| Row | Organism | Source | Accession / set | Strain | Proteins raw | Per gene |
|---|---|---|---|---|---|---|
| 1 | S. cerevisiae S288C | tier | sgd_S288C_R64-4-1_20230830 | S288C | 6,716 | 6,716 |
| 3 | P. kudriavzevii SD108 | tier | pkudriavzevii_SD108_v1 (release repo at commit 8ca6a106) | SD108 | 5,159 | 5,159 |
| 4 | P. kudriavzevii CBS573 | NCBI | GCF_003054445.1 | CBS573 | 5,139 | 5,139 |
| 5 | E. coli K-12 MG1655 | tier | GCA_000005845.2 | K-12 MG1655 | 4,300 | 4,290 |
| 6 | P. putida KT2440 | tier | GCA_000007565.2 | KT2440 | 5,564 | 5,564 |
| 7 | C. glutamicum ATCC 13032 | NCBI | GCF_000011325.1 | ATCC 13032 | 2,941 | 2,941 |
| 8 | B. subtilis 168 | NCBI | GCF_000009045.1 | 168 | 4,237 | 4,237 |
| 9 | B. licheniformis DSM 13 | NCBI | GCF_034478925.1 | ATCC 14580 | 4,169 | 4,169 |
| 10 | K. phaffii GS115 | NCBI | GCF_000027005.1 | GS115 | 5,040 | 5,040 |
| 11 | C. griseus (hamster) | NCBI | GCF_003668045.3 | 17A/GY | 46,638 | 21,776 |
| 12 | H. sapiens GRCh38 | NCBI | GCF_000001405.40 | reference | 136,807 | 20,076 |
| 13 | L. lactis IL1403 | NCBI | GCF_000006865.1 | IL1403 | 2,230 | 2,230 |
| 14 | A. limacinum | absent | GCA_036850685.1 (no annotation) | none | none | none |
| 15 | Y. lipolytica CLIB122 | NCBI | GCF_000002525.2 | CLIB122 | 6,472 | 6,471 |
| 16 | R. toruloides NP11 | NCBI | GCF_000320785.1 | NP11 | 8,140 | 8,140 |
| 17 | C. necator H16 | NCBI | GCF_000009285.1 | H16 | 6,618 | 6,618 |
| 18 | K. marxianus DMKU3-1042 | NCBI | GCF_001417885.1 | DMKU3-1042 | 4,952 | 4,941 |
| 19 | H. bluephagenesis TD01 | NCBI | GCF_054790765.1 | TD01 | 3,635 | 3,635 |
| 20 | O. polymorpha NCYC 495 | NCBI | GCF_001664045.1 | NCYC 495 leu1.1 | 5,155 | 5,153 |
| 21 | V. natriegens ATCC 14048 | NCBI | GCF_001456255.1 | ATCC 14048 | 4,504 | 4,504 |
| 22 | M. extorquens AM1 | NCBI | GCF_000022685.1 | AM1 | 6,151 | 6,151 |
| 23 | L. starkeyi NRRL Y-11557 | NCBI | GCA_001661325.1 | NRRL Y-11557 | 8,183 | 8,182 |
| 24 | Z. bailii IST302 | NCBI | GCA_900162805.1 | IST302 | 5,141 | 5,141 |
| 25 | Z. rouxii CBS 732 | NCBI | GCF_000026365.1 | CBS 732 | 4,991 | 4,991 |
| 26 | L. tetrasporus NRRL Y-64009 | NCBI | GCF_029532465.1 | NRRL Y-64009 | 8,004 | 8,004 |
| 27 | S. paradoxus CBS432 | NCBI | GCF_002079055.1 | CBS432 | 5,542 | 5,538 |
| 28 | S. eubayanus FM1318 | NCBI | GCF_001298625.1 | FM1318 | 5,379 | 5,379 |
| 29 | P. troglodytes | NCBI | GCF_028858775.2 | AG18354 | 109,159 | 22,543 |
| 30 | G. gorilla | NCBI | GCF_029281585.2 | KB3781 | 81,002 | 22,640 |
| 31 | P. abelii | NCBI | GCF_028885655.2 | AG06213 | 81,635 | 22,203 |
| 32 | M. mulatta | NCBI | GCF_049350105.2 | MMU2019108-1 | 109,385 | 21,513 |
| 33 | M. musculus C57BL/6J | NCBI | GCF_000001635.27 | C57BL/6J | 97,339 | 22,198 |
| 34 | R. norvegicus | NCBI | GCF_036323735.1 | BN/NHsdMcwi | 97,483 | 23,209 |
| 35 | G. gallus | NCBI | GCF_016699485.2 | bGalGal1 | 68,683 | 18,023 |

Choices that depart from the NCBI reference assembly (each recorded with its reason in
`conf/organisms.yaml` and the manifest): the named strain was used where it has an annotated
assembly and the reference is another strain (*L. lactis* IL1403 over 14B4, *Y. lipolytica*
CLIB122 over CLIB89(W29), *C. necator* H16 over N-1, *M. extorquens* AM1 over DM4,
*L. starkeyi* NRRL Y-11557 over an unannotated reference). Two need the owner's eye:

- ***Z. bailii*: IST302 stands in for the named CLIB 213.** CLIB 213's GenBank annotation
  (GCA_000442885.1) lists 864 protein-coding genes, a partial annotation of a roughly
  5,000-gene yeast, which would read as a missing proteome on every ortholog axis. IST302
  is the same species with a complete 5,141-gene annotation. This is a strain, not species,
  substitution; the figure labels say IST302.
- ***A. limacinum*: absent.** No annotated assembly at NCBI for *Aurantiochytrium
  limacinum* or *Schizochytrium* (2026-10-19); it stays on the cladogram (Fig 2) and is
  excluded from every proteome axis.

The hamster is the Chinese hamster reference animal (CriGri-PICRH-1.0), not a CHO cell-line
assembly. The S288C proteome is SGD's `orf_trans_all`, which includes the dubious ORFs, so
S288C's per-gene count (6,716) and its ortholog fractions are on a different footing from
NCBI proteomes that omit dubious ORFs.

### Isolate tree and clades

`05_trees.py`: rapidnj on Peter's `1011DistanceMatrixBasedOnSNPs.tab.gz` (sha256 `140da4e5...`;
values are percent non-identical bases, heterozygous differences half-weighted). Clades come
from Supplementary Table 1 (`41586_2018_30_MOESM3_ESM.xls`, the tier copy, byte-identical to
the mirror's `si/si3.xls`; the OCR'd `si/si1.md` does not carry the table): 1,010 of the
1,011 matrix isolates match a Table S1 row and 962 carry a clade (29 clades after merging
the Wine/European subclades and whitespace variants). The one unmatched code is ATK, which
sits at the matrix position where Table S1 lists ARC (CBS1257); hypothesis (untested): a
renaming between the released matrix and the table. It is left unmatched rather than
remapped. ADT is the isolate closest to S288C (018's mean per-ORF divergence 0.0005%).

### Figures

![](assets/images/044-organism-similarity/fig1_claim_protein_divergence_2026-10-19-17-54-49.svg)

Fig. 1 | Protein divergence within *S. cerevisiae*, within *Saccharomyces* and within
mammals on one axis. Each point is a pair; the y axis is 100 minus protein identity (log
scale, inverted; identity on the right). Within *S. cerevisiae* (n = 1,011 isolates): the
mean over S288C reference ORFs of each isolate's protein identity to S288C, from Peter
2018's reference-inferred alleles, with every gap column of a frameshifted or indel-bearing
ORF charged (`06_isolate_protein_identity.py`); the per-isolate median over ORFs, which
frameshifted ORFs do not pull down, gives a median divergence of 0.28%. Every other column:
AAI, the mean percent identity over reciprocal best mmseqs2 hits of one-protein-per-gene
proteomes (`03_mmseqs_rbh.py`); n pairs per column: within *Saccharomyces* 3, within
mammals 28, mammal vs chicken 8, within Saccharomycotina 75, within bacteria 45,
Saccharomycotina vs bacteria 130. Open diamonds: AAI restricted to Eukaryota-level eggNOG
OGs that are single copy in both members, the proxy for Peris et al. 2023's BUSCO AAI.
Point face and edge colors are the taxonomic groups of the two members. Gray band: one
human genome differs from GRCh38 at 10,000 to 12,000 peptide-altering sites (1000 Genomes
Project 2015, doi:10.1038/nature15393; literature value, not computed here), divided by this
study's 11.7 million-residue human per-gene proteome.

![](assets/images/044-organism-similarity/fig2_cladogram_heatmaps_2026-10-19-17-54-49.svg)

Fig. 2 | The organisms torchcell serves or targets on three similarity axes, ordered by the
NCBI taxonomy. Left: NCBI taxonomy cladogram (topology only; ete3 NCBITaxa, `05_trees.py`)
of the 34 reference organisms; the strip is the plan's first group per organism. Heatmaps,
rows and columns in cladogram order: AAI (mean percent identity over reciprocal best hits,
`03_mmseqs_rbh.py`), ortholog Jaccard (RBH count over the union of the two per-gene
proteomes) and EC-4 Jaccard (complete EC numbers from one eggNOG-mapper 2 run, eggNOG 5.0.2,
`04_emapper.py`). Gray: no proteome (*A. limacinum* has no annotated assembly at NCBI) or
the diagonal.

![](assets/images/044-organism-similarity/fig3_taxonomy_vs_aai_nj_2026-10-19-17-54-49.svg)

Fig. 3 | NCBI taxonomy and AAI agree on the large groups. Left: NCBI taxonomy cladogram
(topology only) over the 33 organisms with a proteome. Right: neighbor-joining tree
(Biopython) on d = -ln(AAI/100), rooted with the bacteria as outgroup, drawn as topology
with children rotated to follow the left tree. Lines join the same organism and are colored
by its taxonomic group (`05_trees.py`).

![](assets/images/044-organism-similarity/fig4_isolate_tree_2026-10-19-17-54-49.svg)

Fig. 4 | The 1,011 *S. cerevisiae* isolates. rapidnj neighbor-joining tree on Peter et al.
2018's SNP distance matrix (percent non-identical bases, heterozygous differences
half-weighted), midpoint rooted (`05_trees.py`). Strip: clade from Peter's Supplementary
Table 1 (962 of 1,011 isolates carry one; the 17 largest clades in color, the remaining 12
in one color; Wine/European subclades merged). Arrow: ADT, the isolate with the lowest mean
per-ORF nucleotide divergence from S288C in 018 (0.0005%); S288C itself is not in Peter's
matrix.

![](assets/images/044-organism-similarity/fig5_ortholog_fraction_vs_aai_2026-10-19-17-54-49.svg)

Fig. 5 | Shared orthologs fall with AAI. Each point is one of the 528 pairs of the 33
proteomes: AAI (mean RBH percent identity) against the ortholog fraction, reciprocal best
hits over the smaller per-gene proteome (`03_mmseqs_rbh.py`). Face and edge colors are the
taxonomic groups of the two members.

### Runs

| Step | Slurm job | Wall time | Log |
|---|---|---|---|
| mmseqs2 all-vs-all + RBH | 5894 | 25 min 33 s | `slurm/output/044-mmseqs-rbh_5894.out` |
| Isolate protein identity (first attempt failed on YDR098C's span; fixed by excluding span-mismatched ORFs) | 5899 failed, 5900 | 6 min 16 s | `slurm/output/044-isolate-protid_5900.out` |
| eggNOG-mapper | 5901 | 42 min 25 s | `slurm/output/044-emapper_5901.out` |
| Single-copy OG AAI | 5903 | 39 s | `slurm/output/044-isolate-protid_5903.out` |

### What was not done

- **BUSCO itself.** The BUSCO-restricted AAI is the single-copy eggNOG OG proxy (above);
  compleasm and a current busco were not installable in the orgsim env.
- **An AAI-matched isolate statistic.** The isolate identity uses a global alignment that
  charges every gap column, while species AAI uses local alignments of RBHs with at least
  50% coverage. The two summaries reported (mean and median over ORFs) bracket the
  comparison; isolate proteomes were not run through the same mmseqs2 RBH pipeline.
- **Intron-containing ORFs whose Peter span differs from R64-4-1** (6 ORFs, 6,066
  ORF-isolate rows) are excluded, not rescored.
- **A within-human protein identity computed by us.** The human line is the 1000 Genomes
  count over our proteome length, labeled as a literature value.
- **Animals beyond amniotes.** The "Saccharomycotina is as diverse as Animalia" statement
  is not tested; no fish, insect or nematode proteome is in the set.
- **CLEAN for EC annotation** (the owner's later idea) is not run; eggNOG-mapper is the
  annotator.
- **Figures are timestamped** and not yet approved; the superseded renders from the layout
  iteration were moved to `$DATA_ROOT/data/organism_similarity/superseded_renders/`.

## 2026.10.20 - Figure rework after review

Owner review of the 2026.10.19 figures, verbatim: on Fig 4, "fig4 ... is far too packed.";
on Fig 5, "some dots have outlines but this doesn't show ... is this the plot supposed to
represent similarity via homologous?" Fig 4 is now drawn at the clade level, Fig 5 has one
color per pair class, and a new main figure (Fig 6) puts everything measured from S288C on
one axis. All captions below are written by `07_figures.py` into `results/figure_captions.json`;
the numbers in them come from `results/figure_stats.json`, `results/clade_distance_summary.csv`
and `results/s288c_centered.csv`. Fig 1's markers are unchanged; its legend now lists only
the groups that color a point (the basidiomycete entry, which colored nothing in Fig 1, is
gone). Superseded renders from this iteration were moved to
`$DATA_ROOT/data/organism_similarity/superseded_renders/`; the 2026.10.19 renders embedded
above stay in place.

Typeset review copy of all six figures, the controlled vocabulary, the headline table and
the organism table: `notes-tex/database/044-organism-similarity/044-organism-similarity.pdf`
(every number in it is a `\newcommand` generated by `08_notes_tex_numbers.py`; Fig 6 is its
Figure 1).

![](assets/images/044-organism-similarity/fig6_main_transfer_ladder_2026-10-19-20-40-14.svg)

Fig. 6 | The training isolates reach human/chimp protein divergence from S288C;
*P. kudriavzevii* SD108 lies beyond every vertebrate pair, with 59.5% of its genes in
one-to-one orthology with *S. cerevisiae*. (a) Protein divergence from S288C (100 minus
identity, log scale, inverted; identity on the right), columns left to right by distance,
colored by the partner's taxonomic group. The 1,011 isolates are drawn twice: each
isolate's median over ORFs of protein identity to S288C (circles; median over isolates
99.72%) and its mean over ORFs, which charges every gap column of a frameshifted or
indel-bearing ORF (triangles; median 98.04%, lowest 95.55%, against human/chimp AAI 98.14%).
SD108 (large point, black edge) is at 47.1% AAI from S288C, below the lowest of the 36
vertebrate pairs (71.5%; human/chicken 72.1%); the other Saccharomycotina hosts sit at 46.4
to 59.2%, the mammals and chicken at 41.0 to 41.4% and the bacteria at 35.1 to 37.0%. Right
of the dashed line, the same axis measured from human, as a yardstick (mammals blue,
chicken gray). Gray band: one human genome vs GRCh38 at peptide-altering sites (1000
Genomes 2015, literature value). (b) Ortholog fraction with S288C, reciprocal best hits over
the smaller per-gene proteome, same organisms and order as (a) without the isolates. SD108
shares 3,072 reciprocal best hits with S288C, 59.5% of its 5,159 genes; the other
Saccharomycotina range from 0.410 to 0.868, no bacterium exceeds 0.111 (`07_figures.py`,
table `results/s288c_centered.csv`).

![](assets/images/044-organism-similarity/fig4_clade_tree_within_distance_2026-10-19-20-40-14.svg)

Fig. 4 | Every named *S. cerevisiae* clade but one is tighter than the species as a whole.
(a) Neighbor-joining tree (Biopython) over the 30 groups of Peter et al. 2018's 1,011
isolates: the 29 clades of their Supplementary Table 1 (Wine/European subclades merged) and
the 49 isolates the table gives no clade; the distance between two groups is the mean SNP
distance (percent non-identical bases, heterozygous differences half-weighted) over every
pair of their members, midpoint rooted, branch lengths in percent (`results/clades_nj.nwk`,
matrix `results/clade_snp_distance.csv`). Bold leaf and black dot: the clade holding ADT
(M3. Mosaic region 3), the isolate with the lowest mean per-ORF nucleotide divergence from
S288C in experiment 018 (0.0005%); S288C itself is not in Peter's matrix. (b) SNP distance
between every pair of isolates within a group, same rows. 27 of the 28 named clades with at
least one pair have a median below the median over all 510,555 isolate pairs (1.02%, dashed
gray line); clade medians run from 0.0015% (22. Far East Russian) to 1.03% (M3. Mosaic
region 3), median 0.44% (`results/clade_distance_summary.csv`). Boxes (groups with at least
10 pairs): median, quartiles and whiskers at one and a half times the interquartile range,
outliers not drawn; points: every pair of a smaller group. One color for every group, since
color carries no category here. Log axis.

![](assets/images/044-organism-similarity/fig5_ortholog_fraction_vs_aai_2026-10-19-20-40-14.svg)

Fig. 5 | Shared orthologs fall with AAI. Each point is one of the 528 pairs of the 33
proteomes: AAI, the mean percent identity over reciprocal best mmseqs2 hits, against the
ortholog fraction, the number of reciprocal best hits over the gene count of the smaller
per-gene proteome (`03_mmseqs_rbh.py`). Color is the pair class (n pairs in the legend;
amniote is a mammal or the chicken); a within-group class takes that group's Fig. 1 color,
and a cross-group class takes a color no group uses. Points are drawn largest class first;
the cross-kingdom pairs at the lowest AAI overlap. Within *Saccharomyces* 3, within mammals
28, mammal vs chicken 8, within Saccharomycotina 75, within bacteria 45, Saccharomycotina vs
bacteria 130, Saccharomycotina vs amniote 117, amniote vs bacteria 90, *R. toruloides* vs
Saccharomycotina 13, *R. toruloides* vs amniote 9, *R. toruloides* vs bacteria 10.

Answer to the Fig 5 question: the plot shows how the share of genes with a one-to-one
ortholog (reciprocal best hit) falls as protein identity between the orthologs falls, so it
represents similarity through homologs on both axes, at two levels: how many genes are
shared (y) and how similar the shared ones are (x).

`pair_category` in `07_figures.py` now assigns every one of the 528 pairs a class (it
returned None for the cross-kingdom pairs before); the first six classes are Fig 1's
columns and their Fig 1 counts are unchanged.

## 2026.12.09 - Genome census on the path to P. kudriavzevii, and a two-column manuscript-style document

Question from the owner: walking up the tree from *S. cerevisiae* to its common ancestor
with *P. kudriavzevii*, how many public genomes are there with FASTA + GFF, and how many
at high quality. `scripts/09_genome_census.py` answers it from one NCBI Datasets snapshot
(retrieved 2026-12-10T03:37:49+00:00, 7,673 assemblies after joining GCA/GCF
pairs; both JSON-lines files sha256 pinned in `results/genome_census.json`). Rows are
cumulative; "chr" is assembly level Chromosome or Complete Genome.

| Node | Rank | Assemblies | Assemblies + GFF | Species | Species + GFF | Species chr | Species chr + GFF |
|---|---|---|---|---|---|---|---|
| S. cerevisiae | species | 1,785 | 433 | 1 | 1 | 1 | 1 |
| Saccharomyces | genus | 2,058 | 449 | 22 | 10 | 11 | 9 |
| Saccharomycetaceae | family | 3,066 | 562 | 183 | 51 | 41 | 36 |
| Saccharomycetales | order | 3,090 | 562 | 185 | 51 | 41 | 36 |
| Saccharomycetes | class | 3,496 | 594 | 372 | 67 | 62 | 43 |
| Saccharomycetes + Pichiomycetes | two classes | 7,128 | 850 | 1,044 | 143 | 116 | 71 |
| Saccharomycotina | subphylum | 7,673 | 914 | 1,320 | 175 | 131 | 74 |

NCBI places the two species in different classes that meet only at the subphylum, so the
common-ancestor clade holds at least the two-class row and at most the subphylum row. The
topology was not resolved against a phylogeny. Only NCBI is counted (not Ensembl Fungi,
JGI or annotations released with papers), so the annotated counts are lower bounds.
Per-order counts are in `results/genome_census_orders.csv`, one row per assembly in
`results/genome_census_assemblies.csv`.

Shorkie (Chao et al., bioRxiv 2025 / eLife 2026) is the comparison: its best pretraining
set was 165 genomes "from the Saccharomycetales
order" in the older, broader sense (it lists *Candida albicans* and *Komagataella phaffii*
there), taken with annotations from Ensembl Fungi release
59. The quotes are asserted verbatim against the
torchcell mirror (`chaoPredictingDynamicExpression2025`) by the script.

The notes-tex document is now a two-column trial in the manuscript's order (abstract,
Introduction, Results, Discussion, Methods) with section prose and the census as Table 1:
`notes-tex/database/044-organism-similarity/044-organism-similarity.pdf`. Dropping the
`twocolumn` class option returns it to one column.

## 2026.12.10 - Anchor map: host genome census, problem-first introduction, Supplementary Information

Owner's direction: the document should state the problem (estimate the evolutionary and
genetic distance among the organisms we wish to model, by analogy to familiar species, to
motivate and later guide transfer), name the organism groups (the four database anchors,
other industrial hosts, the species between them with FASTA and maybe GFF, and the
yeast and human comparisons), estimate how many genomes could be captured around the
anchors, keep figures near their sections, and move part of the figure set to an SI.

`scripts/10_host_genome_census.py` counts GenBank assemblies per host species and along
the *E. coli* / *P. putida* lineages with count-only NCBI queries (each response stored
with its command in `results/host_genome_census.json`). The count rule matches the
pair-joined snapshot of script 09 for *S. cerevisiae* and *P. kudriavzevii* and is one
annotated assembly short for Saccharomycotina. Anchor species:

| Species | Assemblies | + GFF | Chromosome level + GFF |
|---|---|---|---|
| *Saccharomyces cerevisiae* | 1,785 | 433 | 130 |
| *Pichia kudriavzevii* | 62 | 7 | 1 |
| *Escherichia coli* | 441,979 | 387,153 | 7,543 |
| *Pseudomonas putida* | 652 | 490 | 136 |

The 18 other microbial host species have 4,101 assemblies,
3,086 annotated (`results/host_genome_census.csv`). The bacterial
path is in `results/bacterial_path_census.csv`. Vertebrate annotated counts are not
used: those annotations sit on the RefSeq copy, which the GenBank rule does not see.

Document changes: main text keeps Fig 1 (transfer ladder) and Fig 2 (genus versus
mammals) with the host table and the yeast-path census; the heatmaps, the taxonomy/AAI
trees, the ortholog scatter and the clade figure are Figures S1 to S4 under three
Supplementary Notes, set in one column. No transfer was run; every transfer statement in
the document is a plan or an expectation.

## 2026.12.10 - Unique genomes across the host species (FASTA first, then GFF)

Owner's question: how many unique FASTA + GFF genomes exist across all industrial
strains, counting FASTA first and GFF second, so the size of an annotation effort is
known.

`scripts/11_unique_genome_census.py` reads NCBI's GenBank and RefSeq assembly summary
tables (one row per current assembly; both files stored with sha256 under
`$DATA_ROOT/data/organism_similarity/assembly_summary/2026-12-11/`, records in
`results/unique_genome_census.json`). A unique genome is one BioSample. An assembly is
annotated when its GenBank row or its RefSeq copy names an annotation. Scope: the 22
microbial anchor and host species of the organism table.

| Set | Species | Assemblies | Unique genomes | + GFF | No GFF | Chromosome level | Chromosome level, no GFF |
|---|---|---|---|---|---|---|---|
| All hosts | 22 | 448,986 | 445,366 | 407,610 | 37,756 | 12,978 | 3,288 |
| Without *E. coli* | 21 | 6,602 | 6,447 | 4,393 | 2,054 | 1,921 | 674 |
| Eukaryotic hosts | 12 | 2,259 | 2,107 | 368 | 1,739 | 781 | 627 |

Per species: `results/unique_genome_census.csv`. 589 of the 627 chromosome-level
eukaryotic genomes with no annotation are *S. cerevisiae*.

Correction to the 2026.12.10 anchor-map entry above: the count-only rule of script 10
undercounts annotated bacterial assemblies, because many annotations sit on the RefSeq
copy. Joining the copies finds 19,467 more annotated *E. coli* assemblies and 107 more
for *P. putida*. The host table in the document now comes from script 11; script 10
feeds only the bacterial path table, whose annotated columns are labeled lower bounds.

Not measured: annotation quality, and whether the 405 extra *E. coli* assemblies in the
later tables are one day of deposits. The proposal to annotate the 627 genomes is a
proposal; nothing was annotated.

## 2026.12.11 - Repository census (reads, GSA, GWH, MycoCosm, AllTheBacteria) and sequencing cost

Scripts: `experiments/044-organism-similarity/scripts/12_repository_census.py` (run with `--retrieve` on 2026-12-11; every downloaded file is recorded with its sha256 in `results/repository_census_files.json`) and `13_resequencing_cost.py`. Outputs: `results/repository_census.{json,csv}`, `results/resequencing_cost.{json,csv}`. Tables 3, 4 and S4 of the notes-tex document are generated from them by `08_notes_tex_numbers.py`.

Definitions. A read sample is one BioSample with a whole-genome sequencing run of genomic DNA in the European Nucleotide Archive (ENA), which mirrors SRA and DRA. Depth is summed bases over the median GenBank genome size of the species, and a deep sample has at least 30-fold depth. A read-only sample has no assembly at NCBI. Potential genomes are the unique NCBI genomes plus the deep read-only samples, an upper bound on distinct strains, because a read sample can be a pool, a population or a second run of a counted strain.

Measured, 22 host species:

| Set | NCBI genomes | Read samples | Deep, read only | Potential |
|---|---|---|---|---|
| S. cerevisiae | 1,634 | 116,177 | 79,329 | 80,963 |
| P. kudriavzevii | 62 | 610 | 591 | 653 |
| E. coli | 438,919 | 505,678 | 157,838 | 596,757 |
| B. subtilis | 1,846 | 4,046 | 3,250 | 5,096 |
| All host species | 445,366 | 631,688 | 244,842 | 690,208 |
| Without E. coli | 6,447 | 126,010 | 87,004 | 93,451 |
| Eukaryotic hosts | 2,107 | 118,348 | 81,241 | 83,348 |

- Only 1,125 of the 116,177 S. cerevisiae read samples have an NCBI assembly; for E. coli it is 335,281 of 505,678.
- The largest S. cerevisiae study among the deep read-only samples is PRJEB27160 with 9,195 samples.
- Other repositories for the 22 species: GSA 11,289 records of category Genome (free-text match on the species name), Genome Warehouse 2,351 assemblies, JGI MycoCosm 50 portals, AllTheBacteria 313,602 high-quality assemblies. JGI GOLD was downloaded and not parsed, so it is not counted.
- ENA retrieval: the search endpoint truncates long responses without an error, so each query of more than 50,000 runs is split by year of first publication and every part is checked against the count endpoint. The count endpoint itself moved between calls (133,183, then 133,202 for S. cerevisiae), so the unsplit total is recorded and not enforced.

Cost of sequencing the record again, prices read on 2026-12-11 with the quoted line stored per price:

| Set | Count | Genomes | Short read, list | Reagent floor |
|---|---|---|---|---|
| S. cerevisiae | assembled | 1,634 | $163,400 | $16,174 |
| S. cerevisiae | potential | 80,963 | $8.10M | $0.80M |
| Without E. coli | potential | 93,451 | $9.35M | $0.91M |
| All host species | potential | 690,208 | $69.0M | $6.18M |

List is SeqCenter 1 Gbp at $100 per sample. The reagent floor is an $8 library (Baym et al. 2015) plus 50-fold sequencing at $3.20 per gigabase (TxGen NovaSeq X 25B), with no labor, extraction or analysis.

Not counted: strains that were built and never sequenced (the double and triple mutants of genetic interaction screens). Their genomes are known by design and they are in no repository.

Document changes: Perspective title, abstract and introduction that follow the argument (goal, limit case, where the data is, where transfer can work, cost); new Results subsections in `sections/repositories.tex`; Methods subsections Repository census and Cost of sequencing; vocabulary entries for persistent entity, contingent observation, read sample, read-only sample, deep read sample and potential genome. The definitions of persistent entity and contingent observation are a draft reading of Fig. 1 and wait for the owner.

Argument figure: `notes/assets/drawio/data-map-argument.gen.py` writes `data-map-argument.drawio`, a five-panel strip with no data. The captioned review page is `notes-tex/database/044-organism-similarity/review/fig-data-map-argument.pdf`. It is not in the document until approved.

Open for the owner:

- Widening the host list to cover 90, 95 or 99% of the strain economy. A literature pass (agent estimate, shares rough, not from a committed script) puts S. cerevisiae, S. pastorianus and C. glutamicum at about 90% by product value, adds A. niger, E. coli, Penicillium rubens, Acremonium chrysogenum and Bacillus thuringiensis for about 95%, and needs about 21 species for 99%. S. pastorianus, A. niger and the filamentous producers are not in the current 22. Adopting a tier needs a sourced, committed script and reruns of scripts 10 to 13.
- Whether to parse JGI GOLD.
- A count of designed strains from the torchcell database as a separate class.
