---
id: gybcitcg2g6wcnd5qy3gjjw
title: Manual_deposits_2026_12_08
desc: ''
updated: 1796796374094
created: 1796796374094
---

## 2026.12.08 - Owner browser downloads deposited into the mirrors

The owner downloaded, in a browser, the supplementary files scripts could not fetch
for eleven yeast dataset papers (43 files in one folder, 9.0 GB). `experiments/database/scripts/manual_deposits_2026_12_08.py`
copies each one into the mirror its to-do entry names
(`experiments/database/results/onboarding_manual_todos.json`), writes `DEPOSIT.md` and
`SHA256SUMS.txt` beside the files, and extends each key's `manifest.json` with a
`manual_browser` record per file ([[torchcell.literature.manual_deposit]]). The owner's
folder is only read; `--verify` re-hashes it and finds every file accounted for and
unchanged. Results: `experiments/database/results/manual_deposits_2026_12_08.json`.

Placement rule. A to-do aimed at the literature mirror gets `si/si<N>.<ext>`, the
naming [[torchcell.literature.capture_si]] uses, so `--ocr-recorded` and the onboarding
pipeline find the files. A to-do aimed at the raw mirror gets `data/<publisher name>`;
a supplementary PDF of such a row still goes to the literature mirror for OCR (Hackett
2016, Li 2016). The browser's ` (n)` suffix is kept only in the record's "arrived as".

### Deposit table

Printed by `python experiments/database/scripts/manual_deposits_2026_12_08.py --table`.

| row | mirror | deposited as | arrived as | bytes | sha256 (first 12) |
|---|---|---|---|---|---|
| nagalakshmi2008 | torchcell-library | `nagalakshmiTranscriptionalLandscapeYeast2008/si/si1.pdf` | `1158441-nagalakshmi-som.pdf` | 4343081 | `4c5110c95f98` |
| nagalakshmi2008 | torchcell-library | `nagalakshmiTranscriptionalLandscapeYeast2008/si/si2.zip` | `1158441_tables_s2_to_s6.zip` | 478137 | `3f4fbe1db9fd` |
| lee2014 | torchcell-library | `leeMappingCellularResponse2014/si/si3.xlsx` | `1250217s1.xlsx` | 6614968 | `9b7164589921` |
| lee2014 | torchcell-library | `leeMappingCellularResponse2014/si/si4.xlsx` | `1250217s2 (1).xlsx` | 10833646 | `6a74854a3e7e` |
| lee2014 | torchcell-library | `leeMappingCellularResponse2014/si/si5.xlsx` | `1250217s3 (1).xlsx` | 44810 | `ecd0bc9b3767` |
| lee2014 | torchcell-library | `leeMappingCellularResponse2014/si/si6.xlsx` | `1250217s4 (1).xlsx` | 164129 | `b766d8b638d9` |
| lee2014 | torchcell-library | `leeMappingCellularResponse2014/si/si7.xlsx` | `1250217s5 (1).xlsx` | 379225 | `f06631b6831e` |
| lee2014 | torchcell-library | `leeMappingCellularResponse2014/si/si8.xlsx` | `1250217s6 (1).xlsx` | 21601 | `3fda01a80b85` |
| lee2014 | torchcell-library | `leeMappingCellularResponse2014/si/si9.xlsx` | `1250217s7 (1).xlsx` | 4605250 | `0e134bcf8a8d` |
| lee2014 | torchcell-library | `leeMappingCellularResponse2014/si/si10.xlsx` | `1250217s8 (1).xlsx` | 20142 | `ea2edac28253` |
| lee2014 | torchcell-library | `leeMappingCellularResponse2014/si/si11.xlsx` | `1250217s9 (1).xlsx` | 5809149 | `3e17eb703f5b` |
| lee2014 | torchcell-library | `leeMappingCellularResponse2014/si/si12.xlsx` | `1250217s10 (1).xlsx` | 372495 | `b685ad54496b` |
| lee2014 | torchcell-library | `leeMappingCellularResponse2014/si/si13.xlsx` | `1250217tables8_revised (1).xlsx` | 385161 | `b0cc930b7fbc` |
| puchta2016 | torchcell-library | `puchtaNetworkEpistaticInteractions2016/si/si1.pdf` | `aaf0965_puchta_sm.pdf` | 7852884 | `7dfb18012519` |
| hackett2016 | torchcell-library | `hackettSystemslevelAnalysisMechanisms2016/si/si1.pdf` | `aaf2786-hackett-sm.pdf` | 3626989 | `724d7a304003` |
| hackett2016 | torchcell-raw | `hackettSystemslevelAnalysisMechanisms2016/data/aaf2786-hackett-sm-table-s7.xlsx` | `aaf2786-hackett-sm-table-s7.xlsx` | 35348 | `942276737f90` |
| hackett2016 | torchcell-raw | `hackettSystemslevelAnalysisMechanisms2016/data/aaf2786-hackett-sm-table-s8.xlsx` | `aaf2786-hackett-sm-table-s8.xlsx` | 16932 | `25267f57288c` |
| hackett2016 | torchcell-raw | `hackettSystemslevelAnalysisMechanisms2016/data/aaf2786-hackett-sm-table-s9.xls` | `aaf2786-hackett-sm-table-s9.xls` | 836705 | `9fc02fa1fb30` |
| braberg2020 | torchcell-library | `brabergGeneticInteractionMapping2020/si/si1.pdf` | `aaz4910_braberg_sm.pdf` | 18549340 | `67a7382c3e59` |
| braberg2020 | torchcell-library | `brabergGeneticInteractionMapping2020/si/si2.pdf` | `aaz4910_mdar_reproducibility_checklist.pdf` | 172487 | `0d104964af7e` |
| braberg2020 | torchcell-library | `brabergGeneticInteractionMapping2020/si/si3.zip` | `aaz4910_data_s1.zip` | 5913899 | `4fd5e8a7b7a7` |
| braberg2020 | torchcell-library | `brabergGeneticInteractionMapping2020/si/si4.zip` | `aaz4910_data_s2.zip` | 234799 | `9ba89c42335a` |
| braberg2020 | torchcell-library | `brabergGeneticInteractionMapping2020/si/si5.zip` | `aaz4910_data_s3.zip` | 16873648 | `55151da3ff6e` |
| braberg2020 | torchcell-library | `brabergGeneticInteractionMapping2020/si/si6.xlsx` | `aaz4910_table_s1.xlsx` | 74208 | `514f744e97ed` |
| braberg2020 | torchcell-library | `brabergGeneticInteractionMapping2020/si/si7.xlsx` | `aaz4910_table_s2.xlsx` | 9983 | `8a7a62008776` |
| braberg2020 | torchcell-library | `brabergGeneticInteractionMapping2020/si/si8.xlsx` | `aaz4910_table_s4.xlsx` | 9556 | `ba87789c7ed7` |
| braberg2020 | torchcell-library | `brabergGeneticInteractionMapping2020/si/si9.xlsx` | `aaz4910_table_s5.xlsx` | 285200 | `ef8bc973c78f` |
| braberg2020 | torchcell-library | `brabergGeneticInteractionMapping2020/si/si10.xlsx` | `aaz4910_table_s6.xlsx` | 14928 | `1a7721d0663a` |
| braberg2020 | torchcell-library | `brabergGeneticInteractionMapping2020/si/si11.xlsx` | `aaz4910_table_s7.xlsx` | 17810 | `8598bd817e24` |
| sadhu2016 | torchcell-library | `sadhuCRISPRdirectedMitoticRecombination2016a/si/si1.pdf` | `sadhu-sm.pdf` | 2708144 | `da4256c46dd1` |
| li2016 | torchcell-library | `liFitnessLandscapeTRNA2016/si/si1.pdf` | `li.sm.pdf` | 645548 | `976fdef50afd` |
| cubillos2013 | torchcell-library | `cubillosHighResolutionMappingComplex2013/si/si20.xlsx` | `tables2.xlsx` | 65470 | `a3bd84047349` |
| brettner2024 | torchcell-library | `brettnerUltraHighthroughputMassively2024/si/si1.xlsx` | `yea3927-sup-0001-supplementary_table_1.xlsx` | 103596 | `1f2af9e3d1a1` |
| brettner2024 | torchcell-library | `brettnerUltraHighthroughputMassively2024/si/si2.xlsx` | `yea3927-sup-0002-supplementary_table_2.xlsx` | 26634 | `ac7e2ddb7129` |
| chica2026 | torchcell-raw | `chicaTimeresolvedFunctionalGenomics2026/data/doi_10_5061_dryad_cfxpnvxdh__v20251206.zip` | `doi_10_5061_dryad_cfxpnvxdh__v20251206.zip` | 9422820263 | `a9e8826eb294` |
| chica2026 | torchcell-raw | `chicaTimeresolvedFunctionalGenomics2026/data/Data_File_S1.xlsx` | `member of doi_10_5061_dryad_cfxpnvxdh__v20251206.zip` | 1128102 | `3b97c101ee48` |
| chica2026 | torchcell-raw | `chicaTimeresolvedFunctionalGenomics2026/data/Data_File_S2.xlsx` | `member of doi_10_5061_dryad_cfxpnvxdh__v20251206.zip` | 52670822 | `a016f8b36468` |
| chica2026 | torchcell-raw | `chicaTimeresolvedFunctionalGenomics2026/data/Data_File_S3.xlsx` | `member of doi_10_5061_dryad_cfxpnvxdh__v20251206.zip` | 1249928 | `0b18e3554a43` |
| chica2026 | torchcell-raw | `chicaTimeresolvedFunctionalGenomics2026/data/Data_File_S4.xlsx` | `member of doi_10_5061_dryad_cfxpnvxdh__v20251206.zip` | 4492658 | `13617725600d` |
| chica2026 | torchcell-raw | `chicaTimeresolvedFunctionalGenomics2026/data/Data_File_S5.xlsx` | `member of doi_10_5061_dryad_cfxpnvxdh__v20251206.zip` | 298213 | `85dc2397de7d` |
| chica2026 | torchcell-raw | `chicaTimeresolvedFunctionalGenomics2026/data/Data_File_S6.xlsx` | `member of doi_10_5061_dryad_cfxpnvxdh__v20251206.zip` | 4009978 | `5b0435a2a2b7` |
| chica2026 | torchcell-raw | `chicaTimeresolvedFunctionalGenomics2026/data/Data_File_S7.xlsx` | `member of doi_10_5061_dryad_cfxpnvxdh__v20251206.zip` | 13419728 | `7542b3bfe15e` |
| chica2026 | torchcell-raw | `chicaTimeresolvedFunctionalGenomics2026/data/Data_File_S8.xlsx` | `member of doi_10_5061_dryad_cfxpnvxdh__v20251206.zip` | 2139178 | `f4a7f9280468` |
| chica2026 | torchcell-raw | `chicaTimeresolvedFunctionalGenomics2026/data/Data_File_S9.xlsx` | `member of doi_10_5061_dryad_cfxpnvxdh__v20251206.zip` | 595878 | `3cd6c9e99b3c` |
| chica2026 | torchcell-raw | `chicaTimeresolvedFunctionalGenomics2026/data/Data_File_S10.xlsx` | `member of doi_10_5061_dryad_cfxpnvxdh__v20251206.zip` | 1856727 | `726c302225bd` |
| chica2026 | torchcell-raw | `chicaTimeresolvedFunctionalGenomics2026/data/Data_File_S11.xlsx` | `member of doi_10_5061_dryad_cfxpnvxdh__v20251206.zip` | 1506440 | `a838832fc4fe` |
| chica2026 | torchcell-raw | `chicaTimeresolvedFunctionalGenomics2026/data/Data_File_S12.xlsx` | `member of doi_10_5061_dryad_cfxpnvxdh__v20251206.zip` | 295062 | `578f1f816741` |
| chica2026 | torchcell-raw | `chicaTimeresolvedFunctionalGenomics2026/data/Data_File_S13.xlsx` | `member of doi_10_5061_dryad_cfxpnvxdh__v20251206.zip` | 175017 | `9b0d5ce1cec2` |
| chica2026 | torchcell-raw | `chicaTimeresolvedFunctionalGenomics2026/data/Data_File_S14.xlsx` | `member of doi_10_5061_dryad_cfxpnvxdh__v20251206.zip` | 5232451 | `c65888771151` |
| chica2026 | torchcell-raw | `chicaTimeresolvedFunctionalGenomics2026/data/Data_File_S18.xlsx` | `member of doi_10_5061_dryad_cfxpnvxdh__v20251206.zip` | 64495448 | `8ced2ddc6b38` |
| chica2026 | torchcell-raw | `chicaTimeresolvedFunctionalGenomics2026/data/Chica_et_al_Data_description_Readme_20251105.rtf` | `member of doi_10_5061_dryad_cfxpnvxdh__v20251206.zip` | 342559 | `3804a7eadea0` |
| chica2026 | torchcell-raw | `chicaTimeresolvedFunctionalGenomics2026/data/README.md` | `member of doi_10_5061_dryad_cfxpnvxdh__v20251206.zip` | 22823 | `86aa16755355` |
| chica2026 | torchcell-raw | `chicaTimeresolvedFunctionalGenomics2026/data/R_code_Chica_et_al.zip` | `member of doi_10_5061_dryad_cfxpnvxdh__v20251206.zip` | 168171 | `ce47fd6d04b2` |
| causton2001 | torchcell-library | `caustonRemodelingYeastGenome2001/si/si1.txt` | `environ.txt` (internet_archive) | 2125203 | `45384dd50d08` |
| causton2001 | torchcell-library | `caustonRemodelingYeastGenome2001/si/si2.txt` | `EDS64data.txt` (direct_url) | 2125223 | `0540fdd41248` |

### Not copied

- `lee.sm (2).pdf` and `lee.sm.v2 (1).pdf` (Lee 2014): the key already held both, byte
  for byte, as `si/si1.pdf` and `paper.pdf`. The key's `paper.pdf` is therefore the
  corrected Supplementary Materials PDF (87 pages), and `si/si2.pdf` (5 pages) is the
  article: the Zotero item's main attachment and supplement are swapped.
- `1250217s9 (2).xlsx` and `1250217tables8_revised (2).xlsx` (Lee 2014): byte-identical
  second downloads of the `(1)` files.
- `pnas.201308265si.pdf` and `sapp.pdf` (Denervaud 2013): the key already held both
  from Wayback captures, as `si/si1.pdf` and `si/si2.pdf`, with OCR text.
- `papv2.pdf` and `papv3.pdf` (Puchta 2016): one file twice, the Science First Release
  article PDF (8 pages), not a supplement. The key's `paper.pdf` is other bytes
  (3,296,560 B, 6 pages) and was left alone.

### OCR

Slurm job 8941 (`--gres=gpu:1 --cpus-per-task=8 --mem=48G --time=02:00:00`, 5 min 52 s,
`HF_HUB_OFFLINE=1`) ran `scripts/lit_capture_si.py <keys> --ocr-recorded` and wrote
`si/si1.md` for Nagalakshmi 2008, Puchta 2016, Hackett 2016, Sadhu 2016 and Li 2016,
and `si/si1.md` and `si/si2.md` for Braberg 2020 (MinerU, standard tier, cuda).

### What the files hold, measured

- **Causton 2001** (#1504). Two public copies of the per-gene table were fetched by
  script and stored as `si/si1.txt` (Young-lab `environ.txt`, Wayback capture
  20101210050841, sha256 `45384dd50d08...`) and `si/si2.txt` (ExpressDB
  `EDS64data.txt`, sha256 `0540fdd41248...`). Each has 6,191 ORF rows (6,191 distinct)
  and 92 columns: ORF, gene, then a value and a detection call for each of 45 samples.
  Of 278,595 value cells, 275,419 are numeric and 3,176 are empty, in both copies. All
  278,595 value cells are equal as text between the copies; all 278,595 call cells
  agree once the Young-lab `1`/`0` is read as ExpressDB's `P`/`A`; the ORF column is
  identical in order. The copies differ in the header of the call columns and in 287
  gene-symbol cells, 281 of which are the Young-lab symbol with a `P` turned into `1`
  in the ExpressDB copy (`ERP2` against `ER12`), so the Young-lab copy is the one to
  read. The third-party claim (6,191 ORFs by 45 samples, copies agree) holds for the
  values and fails for the gene-symbol column.
- **Denervaud 2013** (#1441). Neither PDF holds the per-strain, per-timepoint table.
  `si/si1.md` is the legends of Movies S1 to S4. The SI Appendix (`si/si2.md`) has
  three tables: "Table S1: Summary of the materials and processes used for the
  microfabrication of the molds." (line 669), "Table S2: List of on chip experiments."
  (line 677) and "Table S3: List of features." (line 679). Still blocked.
- **Sadhu 2016** (#1485). `si/si1.md` line 27: "The parent strain used for BY was
  BY4742 (MATα leu2Δ his3Δ ura3Δ lys2Δ), and for RM was YLK2442 (MATa leu2Δ
  his3Δ::NatMX ura3Δ ho::HygMX AMN1<sup>BY</sup>)." Table S2, line 242: "| YLK3218 |
  MATα leu2Δ his3Δ ura3Δ lys2Δ | BY parent | Steven Clarke |"; line 241 lists YLK2442
  as "RM parent". The supplement never writes "YLK3218 is BY4742"; that identity rests
  on the two passages giving the BY parent the same genotype.
- **Li 2016** (#1369). The PDF's Tables S1 to S4 are primers, read numbers, the fitness
  of anticodon mutants and examples of pairwise epistasis (`si/si1.md` lines 213, 226,
  230, 261). The per-genotype fitness table is in no supplementary file; the article
  names NCBI PRJNA311172 for the sequencing data (`paper.md` line 153).
- **Lee 2014** (#1368). None of Tables S1 to S10 is a strain by screen fitness-defect
  matrix (sheet names and dimensions in the results JSON). The supplement's first page
  names the HIPHOP site (chemogenomics.pharmacy.ubc.ca) as the other download location.
- **Nagalakshmi 2008** (#1512). `si/si1.md` line 39: "Yeast strain BY4741(leu2Δ0
  ura3Δ0 met15Δ0 his3Δ1) was grown".
- **Brettner 2024** (#1341). Table 2 sheet "Round 1 RT Barcodes" has a `WellPosition`
  column beside each round-1 primer sequence.
- **Cubillos 2013** (#1514). Table S2 is deposited; the segregant genotypes were not
  in the download. Separately, the key's `si/si1.pdf` (a Wayback capture) is exactly
  1,048,576 B and `pdfinfo` reads no pages from it, and all 19 of its captured SI PDFs
  still have no OCR text after slurm jobs 8697 and 8702.
- **Chica 2026** (#1390). The whole Dryad archive (9,422,820,263 B, 21 stored members)
  is the container in `data/`; 18 members are unpacked beside it and re-read out of the
  archive by `--verify`. `Data_File_S15.zip`, `S16.zip` and `S17.zip` stay inside it.

Not supplied and still blocked: Melamed 2013 (#1444, "You are not authorized to access
this page") and Skelly 2013 (#1321, "This url seems dead").

### Pipeline rows, before and after

`python -m torchcell.onboarding capture-si` was run for the twelve rows (no spend), then
`retry --slug <slug> --stage <stage> --source operator --instruction ...` for the six
rows whose stated blocker was a missing file. No model stage was started: the default
config bills `ANTHROPIC_API_KEY`, and which subscription account a campaign spends on
is the operator's choice.

| row | before | after | note |
|---|---|---|---|
| braberg2020 | gate blocked | gate pending (reopened) | G3 can be measured from Data S1; the YMS196 host question stays |
| causton2001 | gate blocked | gate pending (reopened) | G3 can be measured from `si/si1.txt` |
| nagalakshmi2008 | gate blocked | gate pending (reopened) | strain and Tables S2 to S6 now in the key |
| sadhu2016 | gate blocked | gate pending (reopened) | parent strains named in `si/si1.md` |
| chica2026 | raw blocked | raw pending (reopened) | the Dryad archive is in the raw mirror |
| brettner2024 | loader blocked | loader pending (reopened) | barcode-to-well sheet in `si/si2.xlsx`; ready for the paid loader stage |
| lee2014 | raw blocked | raw blocked | the fitness-defect matrix is still missing |
| li2016 | gate blocked | gate blocked | per-genotype fitness is in no supplementary file |
| puchta2016 | gate blocked | gate blocked | the D343 background needs a ruling; the SM gives its genotype (`si/si1.md` line 29) |
| hackett2016 | gate blocked | gate blocked | the FY host needs a ruling; the files are in place |
| cubillos2013 | gate blocked | gate blocked | four-parent mosaic needs a ruling; genotypes missing |
| denervaud2013 | raw blocked | raw blocked | no per-record table exists in the SI |

The candidate worktrees of braberg2020, causton2001, nagalakshmi2008 and sadhu2016 had
been removed while their branches remained; they were added back on those branches
(`git worktree add` plus `scripts/setup-worktree.sh`) so the reopened gate can run.
