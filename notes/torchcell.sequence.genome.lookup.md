---
id: 9109kcgmvp4p40n0orc9ln3
title: Lookup
desc: ''
updated: 1796792427005
created: 1796792427005
---


## 2026.12.08 - Genome lookup by strain name

`lookup(strain, organism)` reads two documented sources with plain GETs:

- NCBI Datasets v2, `GET /genome/taxon/<taxon>/dataset_report?filters.search_text=<strain>`. A report is kept only when its `organism.infraspecific_names.strain` is the name asked for, ignoring case and punctuation. The search is fuzzy and a fuzzy hit is listed in `other_strains`, never used.
- Known author sites, one `KnownSite` row per site in `database/genome_sites/`. The first row is the Yue 2017 PacBio page.

Annotation is measured, not read off metadata: the assembly directory's `md5checksums.txt` must list the genome FASTA, and the GFF it lists is fetched and its `gene` rows counted.

| Outcome | Meaning | The host stage then |
|---|---|---|
| `annotated` | exactly one source has a FASTA and a GFF with gene rows | deposits it, or adopts the set the tier holds |
| `several_annotated` | more than one does | stops: which is the reference is the owner's decision |
| `fasta_only` | assemblies exist, none annotated | stops: `needs-annotation` |
| `none` | no assembly carries the name | stops: `needs-genome` |

### Measured on 2026-12-08

`python -m torchcell.onboarding genome --organism scerevisiae --strain <name>` for the ten strains deposited by hand in #1598 that were tried (YJM789, Y55, YJM320, YJM326, YJM428, YJM470, YJM981, YJM1133, DBVPG6765, Y12): each lookup returned `annotated` and named the set the tier already holds (10 of 10). SK1 was not tried; it is held for the owner.

The first version of the measurement trusted a listed GFF. W303 then came back `annotated`, because the Princeton assembly GCA_002163515.1 lists `GCA_002163515.1_ASM216351v1_genomic.gff.gz`. That file holds 21 `region` rows and 3 `sequence_feature` rows and no gene (counted from the downloaded file). The lookup now counts gene rows, and W303 is `fasta_only`.

| Strain | Outcome | Candidates |
|---|---|---|
| W303 | `fasta_only` | 4 NCBI assemblies, none with a gene row |
| YPS606 | `fasta_only` | 2 NCBI assemblies |
| Sigma1278b | `fasta_only` | 1 NCBI assembly |
| M22 | `fasta_only` | 3 NCBI assemblies |
| T73 | `fasta_only` | 2 NCBI assemblies |
| YJM1628 | `none` | 0 |
| DH1 (E. coli) | `several_annotated` | GCA_000023365.1 and GCA_000270105.1 |

## 2026.12.09 - The lookup takes the species the source states

`lookup(..., species=<binomial>)` searches NCBI under that species by name (`genome/taxon/Saccharomyces%20paradoxus/dataset_report`; the endpoint takes a scientific name as well as a taxonomy id) and the known sites under that binomial. Without it, the candidate table's organism is used as before. Observed on 2026-12-09: CBS432 under taxon 4932 returns no report, and under `Saccharomyces paradoxus` returns GCA_002079055.1 (ASM207905v1) with its RefSeq copy, one direct query to the Datasets API. The host sweep had reported "no public assembly" for the five S. paradoxus strains of Yue 2017 for that reason.

## 2026.12.10 - Greek beta and NCBI substrain labels

Two changes, both found on the Jervis 2019 host (#1623, "DH10β"):

- `latin_spelling` / `GREEK_TO_LATIN`: `β` (and capital `Β`) is read as `B`, in the NCBI search text and in `strain_key`. Before, `DH10β` was sent to NCBI verbatim and returned no report (`none`). Only beta is mapped; `α` is kept as written, because no source read here states a single-letter Latin spelling for a strain written with it.
- `label_names`: an NCBI label `<strain> substr. <substrain>` also states the substrain. The Durfee DH10B assembly is labeled `K-12 substr. DH10B`, so a lookup of `DH10B` had listed it under "not this strain". The lineage alone (`K-12`) is never returned.

Measured 2026-12-10 with `python -m torchcell.onboarding genome --organism ecoli`: `DH10β` and `DH10B` both return `several_annotated` with four candidates, GCA_030028215.1 (University of Victoria), GCA_000019425.1 (Durfee), GCA_009767665.1 and GCA_006352235.1 (contig level). Before the change: `DH10β` was `none`, and `DH10B` was `several_annotated` with three candidates and the Durfee assembly missing. The lookup still chooses none of them; the deposit of GCA_000019425.1 was made by name through `scripts/provision_bacterial_genomes.py`.

## 2026.12.11 - Spellings that differ only in separators

NCBI's search is literal about separators (measured 2026-12-11: `EthanolRed` returns GCA_019394525.1 only and not the two `Ethanol Red` assemblies, `UWOPS05_217_3` returns GCA_000768095.1 only, `L1374` returns nothing while `L_1374` returns GCA_025727185.1). `lookup(..., spellings=...)` also searches each given spelling, which must be `same_spelling` as the name (equal once spaces, hyphens, underscores and dots are removed; case and every other character kept), and `held_spellings` reads such spellings off the tier (each set's manifest strain and the `strain=` of its NCBI assembly report). The host stage passes them. Live check, read only: with the tier's spellings, `EthanolRed`, `UWOPS05_217_3` and `L1374` each find the assembly of their deposited derived set (`scerevisiae_EthanolRed_ASM2925590v1`, `scerevisiae_UWOPS05-217.3_ASM1939394v1`, `scerevisiae_L1374_ASM2572718v1`); without them none does.
