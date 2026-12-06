---
id: zdte6gtszld3amubb7mjsb5
title: Spell_paper_links
desc: ''
updated: 1796585183294
created: 1796585183294
---

## 2026.12.06 - SPELL paper links

SPELL (Serial Pattern of Expression Levels Locator, Hibbs et al. 2007) is the multi-study *S. cerevisiae* microarray compendium SGD serves at <https://spell.yeastgenome.org/>. SGD publishes the files behind it under `expression/microarray/`, one directory per paper named `<Author>_<Year>_PMID_<pmid>`. Each directory holds a `.README` with the citation, the PMID, the GEO id and one tab-separated row per SPELL dataset (PCL file, short description, number of conditions, tags, number of channels).

### Index

The index is SGD's README bundle, `all_spell_readmes.tar.gz` (364,823 bytes, sha256 `758236c6dccd57ff5f1319dbdb486b35d93e127a5f52e09c3507d84986ebc75b`, Last-Modified 2024-04-25, retrieved 2026-12-06 from `https://downloads.yeastgenome.org/expression/microarray/all_spell_readmes.tar.gz`; the S3 bucket and `sgd-archive.yeastgenome.org` serve the same ETag). It is committed beside the outputs and the script verifies the sha256 before parsing, so the multi-GB PCL archive is never needed. `--fetch` re-downloads it.

PMIDs resolve to DOI, title, journal, first author and year through NCBI E-utilities `esummary` (POST, 200 PMIDs per request, no API key).

### Counts (run of 2026.12.06)

| quantity | value |
|---|---|
| README files (SPELL paper directories) | 603 |
| SPELL datasets (README table rows) | 778 |
| conditions summed over datasets | 16,160 |
| unique papers (unique PMIDs) | 603 |
| papers with a DOI | 602 |
| papers without a DOI (PubMed link used) | 1 |
| cited by a file under `torchcell/datasets/` | 5 |
| in the candidate table or an onboarding batch file | 9 |
| named in an `onboarding` issue (100 scanned) | 5 |
| present by any check | 12 |
| not in torchcell yet | 591 |

The bundle does not match the SPELL front page, which on 2026.12.06 read "This instance of SPELL currently contains 752 datasets representing 15475 total arrays from 576 published studies." The bundle has 778 dataset rows from 603 papers. Its "# conditions" column sums to 16,160, which is not the same quantity as SPELL's "arrays" (a two-channel condition and a one-channel array are counted differently), so the two are not compared further. The cause of the 26-dataset and 27-paper gap is not measured.

One of the five loader hits is weak: `torchcell/datasets/scerevisiae/spell.py` is a generic PCL reader that names `Gasch_2000_PMID_11102521` as an example study, not a provenance loader for Gasch 2000. The other four (Kemmeren 2014, Sameith 2015, Hu 2007, O'Duibhir 2014) are dataset loaders. A one-off cross-check run by hand on 2026.12.06 (not part of the script) matched candidate rows and issues to SPELL papers by GEO accession and by first author plus year, and found no SPELL paper the DOI and PMID checks missed.

### Outputs

- `experiments/database/results/spell_papers.csv`: one row per paper, with the presence columns and the matching files, rows and issue numbers.
- `experiments/database/results/spell_paper_links.md`: the click list, "not in torchcell yet" first, each paper a text line followed by its bare link on its own line, ordered by total conditions.
- `experiments/database/results/spell_index_provenance.json`: index source, retrieval command, sha256, the SPELL front-page statement and the counts.

Run from the repo root: `python experiments/database/scripts/spell_paper_links.py`.
