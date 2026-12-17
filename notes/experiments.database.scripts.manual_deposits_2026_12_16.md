---
id: xq0dzemolu4nyg599nkdbc2
title: Manual_deposits_2026_12_16
desc: ''
updated: 1797487730919
created: 1797487730919
---

## 2026.12.17 - The owner's 2026-12-16 downloads and the MaveDB deposit of Melamed 2013

Script: `experiments/database/scripts/manual_deposits_2026_12_16.py` (run with `python -I`, the downloads are untrusted). Results: `experiments/database/results/manual_deposits_2026_12_16.json`. Precedent: [[experiments.database.scripts.manual_deposits_2026_12_08]].

The owner downloaded twelve supplementary files in a browser on 2026-12-16 (Science, ACS and Wiley refuse scripted requests). They were copied into the literature mirror as `si/si<N>.<ext>` with `DEPOSIT.md`, `SHA256SUMS.txt` and manifest records (`manual_browser`), sha256 checked before and after the copy; no target held other bytes. The owner's folder was only read.

- **Archives** are kept whole and unpacked beside themselves into `si/si<N>/<member path>`; each member is re-read out of its archive by `--verify`. The member lists are pinned by count and by a digest of the sorted `<name> <sha256>` lines.
- **Jervis 2019 code**: `opt-mva-master/deep.py` and `opt-mva-master/svr-rbs.r` stay inside `si/si3.zip`, never unpacked or run.
- **HamediRad 2018** `si/si1.docx` has a text rendering `si/si1.md` (role `si_text`): one line per `<w:p>` paragraph of `word/document.xml`, entities decoded. The Skelly 2013 `.docx` had no such rendering, and its host stage stopped on "a quote is not in ... si1.docx" because the quote checker reads a file as text.
- **Melamed 2013**: the RNA supplement page refuses the owner's login, and the owner accepted MaveDB instead. Score set `urn:mavedb:00000010-a-1` (metadata names PubMed 24064791, doi 10.1261/rna.040709.113, target PAB1) was fetched with `torchcell.literature.retrieve.direct_url` into the raw mirror. Two fetches of each URL returned the same bytes (2026-12-17).

### Deposit table

| row | deposited as | arrived as | bytes | sha256 (first 12) |
|---|---|---|---|---|
| taniguchi2010 | `taniguchiQuantifyingColiProteome2010/si/si1.pdf` | `taniguchi.som.pdf` | 1443458 | `635071216f0e` |
| taniguchi2010 | `taniguchiQuantifyingColiProteome2010/si/si2.zip` | `1188308_supp_tables.zip` | 598324 | `a0c5377c2592` |
| taniguchi2010 | `taniguchiQuantifyingColiProteome2010/si/si2/` (5 members) | members of `si/si2.zip` | | digest `f69b46b2021e` |
| opgenorth2019 | `opgenorthLessonsTwoDesign2019a/si/si1.pdf` | `sb9b00020_si_001.pdf` | 5642581 | `5a6cb87624a0` |
| opgenorth2019 | `opgenorthLessonsTwoDesign2019a/si/si2.xlsx` | `sb9b00020_si_002.xlsx` | 11508 | `3a5c746d0a09` |
| opgenorth2019 | `opgenorthLessonsTwoDesign2019a/si/si3.xlsx` | `sb9b00020_si_003.xlsx` | 52076 | `76f42e7aa549` |
| opgenorth2019 | `opgenorthLessonsTwoDesign2019a/si/si4.xlsx` | `sb9b00020_si_004.xlsx` | 32569 | `53b336ae712e` |
| opgenorth2019 | `opgenorthLessonsTwoDesign2019a/si/si5.xlsx` | `sb9b00020_si_005.xlsx` | 11868 | `4ecc9d99cfc1` |
| jervis2019 | `jervisMachineLearningDesigned2019a/si/si1.pdf` | `sb8b00398_si_001.pdf` | 1552207 | `29b1b0b3ce3f` |
| jervis2019 | `jervisMachineLearningDesigned2019a/si/si2.xlsx` | `sb8b00398_si_002.xlsx` | 23041 | `9037bc026f74` |
| jervis2019 | `jervisMachineLearningDesigned2019a/si/si3.zip` | `sb8b00398_si_003.zip` | 96974 | `52d956eecf48` |
| jervis2019 | `jervisMachineLearningDesigned2019a/si/si4.zip` | `sb8b00398_si_004.zip` | 714734 | `018370e657e2` |
| jervis2019 | `jervisMachineLearningDesigned2019a/si/si3/` (11 members) | members of `si/si3.zip` | | digest `ce814c2c97cd` |
| jervis2019 | `jervisMachineLearningDesigned2019a/si/si4/` (106 members) | members of `si/si4.zip` | | digest `d3611de64cdc` |
| hamedirad2018 | `hamediradRNAiAssistedGenome2018/si/si1.docx` | `bit26570-sup-0001-suppdata-s1.docx` | 235853 | `1a9342199c00` |
| hamedirad2018 | `hamediradRNAiAssistedGenome2018/si/si1.md` | text rendering of `si/si1.docx` | 3127 | `6b220717b238` |
| melamed2013 | `torchcell-raw/melamedDeepMutationalScanning2013/data/urn_mavedb_00000010-a-1.json` | `https://api.mavedb.org/api/v1/score-sets/urn:mavedb:00000010-a-1` (direct_url) | 11349 | `e3eb31e8bf94` |
| melamed2013 | `torchcell-raw/melamedDeepMutationalScanning2013/data/urn_mavedb_00000010-a-1.scores.csv` | `https://api.mavedb.org/api/v1/score-sets/urn:mavedb:00000010-a-1/scores` (direct_url) | 2945766 | `33c88e914557` |
| melamed2013 | `torchcell-raw/melamedDeepMutationalScanning2013/data/urn_mavedb_00000010-a-1.counts.csv` | `https://api.mavedb.org/api/v1/score-sets/urn:mavedb:00000010-a-1/counts` (direct_url) | 2376537 | `4da04434385d` |
| melamed2013 | `torchcell-raw/melamedDeepMutationalScanning2013/data/urn_mavedb_00000010-a.experiment.json` | `https://api.mavedb.org/api/v1/experiments/urn:mavedb:00000010-a` (direct_url) | 3853 | `55f05fb12395` |

### Verification (`--verify`, 2026-12-17)

12 deposited files, 122 archive members (5 + 11 + 106) matched against their archives, 1 docx text rendering and 4 MaveDB files re-hashed; the owner's folder holds exactly the 12 recorded files, unchanged.

### OCR

Slurm job 9853 (`--gres=gpu:1`, `scripts/lit_capture_si.py <key> --ocr-recorded`, MinerU from the `torchcell-mineru` env, 2 min 38 s) wrote `si/si1.md` for Taniguchi 2010, Opgenorth 2019 and Jervis 2019. No existing markdown was touched.

- Taniguchi 2010: the SOM text carries the captions of Tables S1 to S6 (`si/si1.md` lines 781 to 797). Table S4 is the one table not in the zip, because it is printed inside the PDF itself: line 787 is its caption, "Table S4. Burst frequency (a) and size (b) of library strains compared to the steady-state noise", followed by a three-row table (CorA, YbdG, YcjF). Nothing of Tables S1 to S6 is missing from the mirror.
- Jervis 2019: the PDF contents list Tables S1, S3, S5 and S6 (`si/si1.md` lines 16 to 19), as the article says.

### Melamed 2013 on MaveDB (measured)

| quantity | value |
|---|---|
| rows in the scores CSV | 40,852 (equals `numVariants`) |
| single amino acid substitutions | 1,244 (paper: 1,246) |
| double amino acid substitutions | 39,608 (paper: 39,912) |
| three or more substitutions | 0 |
| rows with a missing score | 0 |
| count columns | none (the counts CSV holds the identifier columns only) |
| paper variants after the 40-read cutoff | 110,745 |
| paper variants not in MaveDB | 69,893 |

Scale of the score: the score-set methodText says "Log ratio scores were calculated using the Enrich software package and normalized to the wild type score", yet every score is positive (min 0.0024, max 2.869). Five enrichment scores the paper quotes in paper.md agree with the MaveDB rows to the paper's rounding (MaveDB position + offset 125 = paper position): F170V 0.04 vs p.Phe45Val 0.0410, K166Q 0.65 vs p.Lys41Gln 0.6549, G150A 0.62 vs p.Gly25Ala 0.6173, G150S 0.66 vs p.Gly25Ser 0.6568, Q194C 2.9 vs p.Gln69Cys 2.8688. So the stored score is the paper's wild-type-normalized enrichment score (not log2), measured on these five rows. `hgvs_nt` is NA in every row, so no nucleotide-level variants are released on MaveDB.

### HamediRad 2018: what the supplement says about SR8

`si/si1.md` line 110 is the only line naming SR8: "Table S2. Calculated p-value using a two-sample unequal-variance t-test for evaluating the statistical significance of the improvements of best mutants of the second round over SR8 strain at different time points. The data is obtained by performing experiments with three biological replicates." No line names a background, a parent strain (SR7, D452-2) or a sequence accession. The SR8 host stays with the owner.
