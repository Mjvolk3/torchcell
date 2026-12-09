---
id: 792pr6ckjumy2xrjjxl5b2p
title: Derived_annotation_liftover
desc: ''
updated: 1796791219771
created: 1796791219771
---

## 2026.12.08 - Liftoff validation on annotated genomes, and the fourteen FASTA-only hosts

`experiments/database/scripts/derived_annotation_liftover.py` measures whether lifting the SGD S288C R64-4-1 annotation onto another *S. cerevisiae* assembly gives gene models good enough to stand in where the assembly's source released none. It decides nothing: no host is marked annotated, readable or admissible (`torchcell/candidates/gates.py` and `torchcell/datamodels/schema.py` are untouched). The module is [[torchcell.sequence.genome.derived_annotation]]; the deposits are in [[scripts.provision_yeast_derived_annotation]].

### Tool

Liftoff v1.6.3 with minimap2 2.31-r1302, chosen from its documentation: it aligns each reference gene to the target with minimap2 and projects the exon and CDS structure, keeping the reference IDs, and it writes the features it could not place to a separate list. Neither tool was installed, so both went into a new conda environment, `torchcell-liftoff` (python 3.11.18, gffutils 0.14, pysam 0.24.1, parasail-python 1.3.4), created with `conda create -n torchcell-liftoff -c conda-forge -c bioconda --override-channels python=3.11 liftoff=1.6.3 minimap2`. Its 71 packages are pinned by URL in `experiments/database/scripts/derived_annotation_liftoff_env.txt` (`conda list --explicit`). Nothing was installed into `torchcell`, `base` or `swanki-mineru`.

Every alignment parameter is Liftoff's default (coverage 0.5, sequence identity 0.5, no flank, no extra copies). `-f` restricts the lift to nine gene-level types (`gene`, `pseudogene`, `blocked_reading_frame` and the six RNA gene types), 7,063 features; Ty genes are not lifted. The `polish` arm adds `-polish`.

### How it was run

```bash
sbatch --export=ALL,TORCHCELL_SRC=$WT,MODE=validate experiments/database/scripts/derived_annotation_liftover.slurm   # job 8927
sbatch --export=ALL,TORCHCELL_SRC=$WT,MODE=hosts,REFETCH_DIR=$R experiments/database/scripts/derived_annotation_liftover.slurm   # job 8928
python experiments/database/scripts/derived_annotation_liftover.py hosts --refetch-dir $R
python experiments/database/scripts/derived_annotation_liftover.py table --hosts experiments/database/results/derived_annotation_hosts.json
python experiments/database/scripts/derived_annotation_liftover.py search --strain D452-2 --out experiments/database/results/derived_annotation_ncbi_search_D452-2.json
```

Both jobs are CPU only (16 cores, 32 G; wall 6 min 59 s and 8 min 22 s). The tables below are the output of `table`, not typed. Results: `experiments/database/results/derived_annotation_validation.{json,csv}`, `derived_annotation_hosts.{json,csv}`, `derived_annotation_ncbi_search_D452-2.json`.

### Validation: the method on genomes that have their own annotation

Targets are four tier sets with an annotation the method did not produce: the Yue 2017 SK1, Y12 and DBVPG6765 PacBio assemblies (nuclear plus mitochondrial FASTA; the authors' GFF) and the Duke YJM981 NCBI assembly (NCBI GFF). S288C lifted onto itself is the control. All counts are from slurm job 8927.

Validation, job 8927, Liftoff v1.6.3, minimap2 2.31-r1302; reproducible under one hash seed: True; seed-sensitive genes (2): YLR467C-A, YOR396C-A

**Table 1. Features and open reading frames lifted.** "Features lifted" is over the 7,063 gene-level features. The ORF columns are over SGD `gene` features with a CDS that are intact on S288C itself (6,579 nuclear, all of them intact; 5,238 of those Verified; 28 mitochondrial). An ORF is intact when its length is a multiple of 3, it starts with ATG, it ends in a stop codon and it holds no internal stop; the mitochondrial ORFs are read under translation table 3. "Intact" is a fraction of the ORFs lifted.

| Target | Arm | Features lifted | Unplaced | Verified ORFs lifted | Verified intact | All nuclear ORFs lifted | All nuclear intact | Mito ORFs intact |
|---|---|---|---|---|---|---|---|---|
| S288C R64 onto itself (control) | default | 7,060 / 7,063 (100.0%) | 3 | 5,238 / 5,238 (100.0%) | 5,238 / 5,238 (100.0%) | 6,576 / 6,579 (100.0%) | 6,576 / 6,576 (100.0%) | 28 / 28 (100.0%) |
| SK1 (Yue 2017) | default | 6,957 / 7,063 (98.5%) | 106 | 5,200 / 5,238 (99.3%) | 5,073 / 5,200 (97.6%) | 6,497 / 6,579 (98.8%) | 6,034 / 6,497 (92.9%) | 13 / 28 (46.4%) |
| Y12 (Yue 2017) | default | 6,926 / 7,063 (98.1%) | 137 | 5,193 / 5,238 (99.1%) | 5,090 / 5,193 (98.0%) | 6,465 / 6,579 (98.3%) | 6,060 / 6,465 (93.7%) | 13 / 27 (48.1%) |
| DBVPG6765 (Yue 2017) | default | 6,954 / 7,063 (98.5%) | 109 | 5,202 / 5,238 (99.3%) | 5,113 / 5,202 (98.3%) | 6,496 / 6,579 (98.7%) | 6,178 / 6,496 (95.1%) | 15 / 26 (57.7%) |
| YJM981 (NCBI, Duke) | default | 6,928 / 7,063 (98.1%) | 135 | 5,183 / 5,238 (98.9%) | 5,099 / 5,183 (98.4%) | 6,449 / 6,579 (98.0%) | 6,132 / 6,449 (95.1%) | 13 / 27 (48.1%) |
| S288C R64 onto itself (control) | polish | 7,060 / 7,063 (100.0%) | 3 | 5,238 / 5,238 (100.0%) | 5,238 / 5,238 (100.0%) | 6,576 / 6,579 (100.0%) | 6,576 / 6,576 (100.0%) | 28 / 28 (100.0%) |
| SK1 (Yue 2017) | polish | 6,957 / 7,063 (98.5%) | 106 | 5,200 / 5,238 (99.3%) | 5,081 / 5,200 (97.7%) | 6,497 / 6,579 (98.8%) | 6,048 / 6,497 (93.1%) | 12 / 28 (42.9%) |
| Y12 (Yue 2017) | polish | 6,926 / 7,063 (98.1%) | 137 | 5,193 / 5,238 (99.1%) | 5,095 / 5,193 (98.1%) | 6,465 / 6,579 (98.3%) | 6,066 / 6,465 (93.8%) | 13 / 27 (48.1%) |
| DBVPG6765 (Yue 2017) | polish | 6,954 / 7,063 (98.5%) | 109 | 5,202 / 5,238 (99.3%) | 5,118 / 5,202 (98.4%) | 6,496 / 6,579 (98.7%) | 6,185 / 6,496 (95.2%) | 15 / 26 (57.7%) |
| YJM981 (NCBI, Duke) | polish | 6,928 / 7,063 (98.1%) | 135 | 5,183 / 5,238 (98.9%) | 5,104 / 5,183 (98.5%) | 6,449 / 6,579 (98.0%) | 6,137 / 6,449 (95.2%) | 13 / 27 (48.1%) |

**Table 2. Coordinate agreement with the target's own annotation.** "Genes both have" is the genes the lifted GFF and the native annotation each hold once under one S288C systematic name (Yue 2017: the gene's `Name`; Duke: the CDS note "corresponds to s288c ..."). Exact CDS means the same sequence, strand and every CDS segment. "Same stop only" is a different start with the same stop. "Lifted only" is lifted ORFs the native annotation does not name, with the Verified ones in parentheses.

| Target | Arm | Genes both have (n) | Exact CDS | Same span | Same stop only | Other overlap | Different locus | Exact, given lifted ORF intact | Native only | Lifted only (Verified) |
|---|---|---|---|---|---|---|---|---|---|---|
| S288C R64 onto itself (control) | default | 6,604 | 6,604 / 6,604 (100.0%) | 0 | 0 | 0 | 0 | 6,604 / 6,604 (100.0%) | 3 | 0 (0) |
| SK1 (Yue 2017) | default | 5,369 | 5,110 / 5,369 (95.2%) | 18 | 146 | 81 | 14 | 5,110 / 5,254 (97.3%) | 4 | 1,156 (191) |
| Y12 (Yue 2017) | default | 5,364 | 5,113 / 5,364 (95.3%) | 20 | 143 | 71 | 17 | 5,113 / 5,261 (97.2%) | 5 | 1,128 (191) |
| DBVPG6765 (Yue 2017) | default | 5,385 | 5,156 / 5,385 (95.7%) | 13 | 144 | 62 | 10 | 5,156 / 5,299 (97.3%) | 6 | 1,137 (185) |
| YJM981 (NCBI, Duke) | default | 5,454 | 5,417 / 5,454 (99.3%) | 2 | 9 | 12 | 14 | 5,417 / 5,436 (99.7%) | 6 | 1,022 (158) |
| S288C R64 onto itself (control) | polish | 6,604 | 6,604 / 6,604 (100.0%) | 0 | 0 | 0 | 0 | 6,604 / 6,604 (100.0%) | 3 | 0 (0) |
| SK1 (Yue 2017) | polish | 5,369 | 5,116 / 5,369 (95.3%) | 18 | 144 | 77 | 14 | 5,116 / 5,261 (97.2%) | 4 | 1,156 (191) |
| Y12 (Yue 2017) | polish | 5,364 | 5,117 / 5,364 (95.4%) | 20 | 143 | 67 | 17 | 5,117 / 5,265 (97.2%) | 5 | 1,128 (191) |
| DBVPG6765 (Yue 2017) | polish | 5,385 | 5,161 / 5,385 (95.8%) | 13 | 142 | 59 | 10 | 5,161 / 5,304 (97.3%) | 6 | 1,137 (185) |
| YJM981 (NCBI, Duke) | polish | 5,454 | 5,422 / 5,454 (99.4%) | 2 | 8 | 8 | 14 | 5,422 / 5,441 (99.7%) | 6 | 1,022 (158) |

**Table 3. Protein identity to S288C, Verified nuclear ORFs.** Identical columns over all columns of a global BLOSUM62 alignment (gap open -10, extend -0.5) of the lifted ORF's translation against the S288C protein; n is the Verified ORFs lifted.

| Target | Arm | Protein identical to S288C | Identity >= 0.99 | Identity >= 0.95 | Median identity |
|---|---|---|---|---|---|
| S288C R64 onto itself (control) | default | 5,238 / 5,238 (100.0%) | 5,238 / 5,238 (100.0%) | 5,238 / 5,238 (100.0%) | 1.0000 |
| SK1 (Yue 2017) | default | 1,418 / 5,200 (27.3%) | 4,310 / 5,200 (82.9%) | 5,103 / 5,200 (98.1%) | 0.9960 |
| Y12 (Yue 2017) | default | 1,582 / 5,193 (30.5%) | 4,461 / 5,193 (85.9%) | 5,114 / 5,193 (98.5%) | 0.9968 |
| DBVPG6765 (Yue 2017) | default | 2,218 / 5,202 (42.6%) | 4,674 / 5,202 (89.9%) | 5,132 / 5,202 (98.7%) | 0.9983 |
| YJM981 (NCBI, Duke) | default | 2,168 / 5,183 (41.8%) | 4,643 / 5,183 (89.6%) | 5,115 / 5,183 (98.7%) | 0.9982 |
| S288C R64 onto itself (control) | polish | 5,238 / 5,238 (100.0%) | 5,238 / 5,238 (100.0%) | 5,238 / 5,238 (100.0%) | 1.0000 |
| SK1 (Yue 2017) | polish | 1,418 / 5,200 (27.3%) | 4,311 / 5,200 (82.9%) | 5,106 / 5,200 (98.2%) | 0.9960 |
| Y12 (Yue 2017) | polish | 1,582 / 5,193 (30.5%) | 4,463 / 5,193 (85.9%) | 5,116 / 5,193 (98.5%) | 0.9968 |
| DBVPG6765 (Yue 2017) | polish | 2,218 / 5,202 (42.6%) | 4,675 / 5,202 (89.9%) | 5,133 / 5,202 (98.7%) | 0.9983 |
| YJM981 (NCBI, Duke) | polish | 2,168 / 5,183 (41.8%) | 4,644 / 5,183 (89.6%) | 5,115 / 5,183 (98.7%) | 0.9982 |

What the tables show, observed:

- **Placement.** 98.0% to 98.8% of the 6,579 nuclear ORFs lift (n = 4 genomes), and 98.9% to 99.3% of the 5,238 Verified ones. The control places 7,060 of 7,063 features on S288C itself, so 3 features (`YBL107W-A`, `YER138W-A`, `YMR046W-A`) are unplaced even with no divergence. 22 of the 24 `rRNA_gene` features are unplaced in each of the three Yue genomes.
- **Coordinate agreement.** Of the genes both annotations hold, 95.2% to 95.7% have exactly the native CDS in the three Yue genomes (n = 5,364 to 5,385) and 99.3% in YJM981 (n = 5,454). Restricted to lifted ORFs that are intact, exact agreement is 97.2% to 97.3% (Yue) and 99.7% (YJM981). The largest disagreement class in the Yue genomes is "same stop only", 143 to 146 genes each. 10 to 17 genes per genome land at a different locus than the native annotation gives.
- **Intact ORFs.** 97.6% to 98.4% of lifted Verified ORFs are intact; over all nuclear ORFs it is 92.9% to 95.1%, the difference being Dubious and Uncharacterized ORFs (SK1, `orfs` strata of the result JSON: 180 of 660 lifted Dubious ORFs and 156 of 637 lifted Uncharacterized ORFs are not intact, against 127 of 5,200 Verified).
- **Mitochondrion.** 13 to 15 of 26 to 28 lifted mitochondrial ORFs are intact. The lifted mitochondrial gene models are not usable as they stand.
- **`-polish` changes little.** It moves 5 to 8 more Verified ORFs to intact and 4 to 6 more genes to exact agreement per genome. The deposit uses the default arm.
- **What cannot be checked.** 1,022 to 1,156 lifted ORFs per genome have no uniquely named native gene to compare with (158 to 191 of them Verified).

Inferred, not measured:

- Hypothesis (untested): a lifted ORF that is not intact is a real difference in that strain (a frameshift or a stop the strain carries), an assembly error, or a misprojection, and this study does not separate the three. Liftoff projects the S288C structure whether or not the target still has an open frame, where an annotator would call a shorter ORF or a pseudogene.
- Hypothesis (untested): the "same stop only" class is two annotations choosing different start codons, not a liftover error.
- The two native annotations are not fully independent of S288C. The Yue 2017 GFF names genes by their S288C ortholog and the Duke CDS notes read "corresponds to s288c ...", so both pipelines used S288C as evidence; I have not read either paper's annotation method for this note. YJM981's higher agreement may reflect that shared ancestry of the annotation and not a better lift.

### Reproducibility, and the paralog problem it exposed

Two lifts of SK1 under the same hash seed gave byte-identical labeled GFFs (job 8927, `reproducible: true`). That is not Liftoff's default behavior: with Python's hash seed left random, six lifts of SK1 gave three different outputs (job 8925), and the first validation run (job 8920) reported `reproducible: false`. The runs differed only in which of two identical paralogs received which locus (YRF1-3 `YGR296W` and YRF1-7 `YPL283C` swapped between chrVIII and chrXIV, every coordinate unchanged). With `PYTHONHASHSEED=0`, six lifts (three at one thread, three at sixteen) were identical (job 8926), so the seed is pinned in `run_liftoff` and recorded in each derivation record. Across seeds 0, 1 and 2, two of SK1's lifted features changed placement (`YLR467C-A`, `YOR396C-A`; job 8927).

The consequence: for a gene with an identical copy elsewhere in the genome, the NAME on a lifted locus is arbitrary. The pinned seed makes it repeatable, not correct.

### The fourteen FASTA-only hosts

Same method, default arm, one lift per assembly, slurm job 8928. No native annotation exists, so there is no coordinate-agreement column.

Hosts, job(s) 8928

**Table 4. Liftover onto the FASTA-only host assemblies.** Columns as in Table 1; "Verified identity >= 0.99" is the Verified ORFs whose protein is at least 99% identical to S288C's, over those lifted. "Mito ORFs lifted" is over the 28 mitochondrial ORFs.

| Strain | Accession | Sequences | Mb | Features lifted | Unplaced | Verified ORFs lifted | Verified intact | All nuclear ORFs lifted | All nuclear intact | Verified identity >= 0.99 | Mito ORFs lifted |
|---|---|---|---|---|---|---|---|---|---|---|---|
| W303 | GCA_002163515.1 | 21 | 12.43 | 7,020 / 7,063 (99.4%) | 43 | 5,223 / 5,238 (99.7%) | 5,161 / 5,223 (98.8%) | 6,546 / 6,579 (99.5%) | 6,409 / 6,546 (97.9%) | 5,084 / 5,223 (97.3%) | 28 / 28 (100.0%) |
| W303 | GCA_000292815.1 | 18 | 12.15 | 6,977 / 7,063 (98.8%) | 86 | 5,206 / 5,238 (99.4%) | 4,819 / 5,206 (92.6%) | 6,500 / 6,579 (98.8%) | 5,927 / 6,500 (91.2%) | 4,774 / 5,206 (91.7%) | 28 / 28 (100.0%) |
| YPH499 | GCA_026000965.1 | 17 | 12.31 | 7,020 / 7,063 (99.4%) | 43 | 5,213 / 5,238 (99.5%) | 5,194 / 5,213 (99.6%) | 6,538 / 6,579 (99.4%) | 6,477 / 6,538 (99.1%) | 5,143 / 5,213 (98.7%) | 28 / 28 (100.0%) |
| YPH499 | GCA_000766375.2 | 344 | 11.67 | 6,837 / 7,063 (96.8%) | 226 | 5,185 / 5,238 (99.0%) | 5,066 / 5,185 (97.7%) | 6,451 / 6,579 (98.1%) | 6,240 / 6,451 (96.7%) | 4,998 / 5,185 (96.4%) | 28 / 28 (100.0%) |
| YPS606 | GCA_022695695.1 | 16 | 11.92 | 6,925 / 7,063 (98.0%) | 138 | 5,200 / 5,238 (99.3%) | 5,040 / 5,200 (96.9%) | 6,504 / 6,579 (98.9%) | 6,013 / 6,504 (92.5%) | 4,543 / 5,200 (87.4%) | 0 / 28 (0.0%) |
| BC187 | GCA_025727225.1 | 16 | 11.83 | 6,909 / 7,063 (97.8%) | 154 | 5,203 / 5,238 (99.3%) | 5,068 / 5,203 (97.4%) | 6,493 / 6,579 (98.7%) | 6,112 / 6,493 (94.1%) | 4,618 / 5,203 (88.8%) | 0 / 28 (0.0%) |
| DBVPG1373 | GCA_019394655.1 | 285 | 11.30 | 6,642 / 7,063 (94.0%) | 421 | 5,137 / 5,238 (98.1%) | 4,944 / 5,137 (96.2%) | 6,345 / 6,579 (96.4%) | 5,929 / 6,345 (93.4%) | 4,525 / 5,137 (88.1%) | 3 / 28 (10.7%) |
| Ethanol Red | GCA_029255905.1 | 157 | 11.52 | 6,771 / 7,063 (95.9%) | 292 | 5,163 / 5,238 (98.6%) | 5,010 / 5,163 (97.0%) | 6,400 / 6,579 (97.3%) | 5,985 / 6,400 (93.5%) | 4,387 / 5,163 (85.0%) | 26 / 28 (92.9%) |
| FL100 | GCA_000766515.2 | 402 | 11.60 | 6,750 / 7,063 (95.6%) | 313 | 5,175 / 5,238 (98.8%) | 4,985 / 5,175 (96.3%) | 6,423 / 6,579 (97.6%) | 6,094 / 6,423 (94.9%) | 4,821 / 5,175 (93.2%) | 28 / 28 (100.0%) |
| L1374 | GCA_025727185.1 | 16 | 11.83 | 6,947 / 7,063 (98.4%) | 116 | 5,212 / 5,238 (99.5%) | 5,120 / 5,212 (98.2%) | 6,527 / 6,579 (99.2%) | 6,188 / 6,527 (94.8%) | 4,677 / 5,212 (89.7%) | 0 / 28 (0.0%) |
| NCYC110 | GCA_019394265.1 | 299 | 11.32 | 6,647 / 7,063 (94.1%) | 416 | 5,141 / 5,238 (98.1%) | 4,936 / 5,141 (96.0%) | 6,343 / 6,579 (96.4%) | 5,823 / 6,343 (91.8%) | 4,117 / 5,141 (80.1%) | 11 / 28 (39.3%) |
| NCYC361 | GCA_947344455.1 | 17 | 11.99 | 6,708 / 7,063 (95.0%) | 355 | 5,134 / 5,238 (98.0%) | 4,958 / 5,134 (96.6%) | 6,369 / 6,579 (96.8%) | 5,949 / 6,369 (93.4%) | 4,525 / 5,134 (88.1%) | 8 / 28 (28.6%) |
| UWOPS05-217.3 | GCA_019393945.1 | 283 | 11.42 | 6,692 / 7,063 (94.7%) | 371 | 5,144 / 5,238 (98.2%) | 4,943 / 5,144 (96.1%) | 6,355 / 6,579 (96.6%) | 5,854 / 6,355 (92.1%) | 4,083 / 5,144 (79.4%) | 27 / 28 (96.4%) |
| YS9 | GCA_000766165.2 | 851 | 11.61 | 6,632 / 7,063 (93.9%) | 431 | 5,162 / 5,238 (98.5%) | 4,716 / 5,162 (91.4%) | 6,393 / 6,579 (97.2%) | 5,639 / 6,393 (88.2%) | 4,320 / 5,162 (83.7%) | 12 / 28 (42.9%) |

Observed:

- **Placement** of Verified ORFs is 98.0% to 99.7% across the 14 assemblies; of all 7,063 features, 93.9% to 99.4%. The assemblies of 157 to 851 sequences leave 226 to 431 features unplaced, against 43 to 154 for those of 16 to 21 sequences, NCYC361 excepted (17 sequences, 355 unplaced).
- **Intact Verified ORFs** range from 91.4% (YS9) to 99.6% (YPH499 GCA_026000965.1). The two W303 assemblies differ: 98.8% for GCA_002163515.1 (2017) against 92.6% for GCA_000292815.1 (2013), the same strain. The two YPH499 assemblies give 99.6% and 97.7%.
- **Mitochondrion.** YPS606, BC187 and L1374 have no mitochondrial ORF placed (0 of 28); each of those assemblies holds 16 sequences (Table 4), one per nuclear chromosome.

Inferred, not measured: the W303 gap between two assemblies of one strain (387 non-intact Verified ORFs against 62) is too large to be strain biology, so I expect assembly base errors in the 2013 assembly; I have not measured its error rate. On that reading the intact-ORF fraction is as much a measure of the assembly as of the method.

### D452-2

`search --strain D452-2` (NCBI E-utilities, 2026-12-08): the assembly database returns **0** records for `"D452-2"[All Fields] AND "Saccharomyces cerevisiae"[Organism]`. BioSample returns 14 (SAMN03652742 "Saccharomyces cerevisiae DX123", SAMD01618857, and SAMN04267388 to SAMN04267399, "JCLIA001A" to "JCLIA002F"); none is an assembly, and what each sample is was not examined. D452-2 has no public assembly to lift onto.

### What this is evidence for

Measured: on four annotated genomes the lift places about 99% of Verified ORFs, and where it can be checked the lifted CDS is exactly the native one for 95% to 99% of genes. Not measured: correctness for the roughly 1,100 lifted ORFs per genome with no native counterpart, anything about genes the strain has and S288C lacks (a lift can only place S288C's genes), and accuracy on fragmented assemblies, since all four validation genomes are chromosome-level.
