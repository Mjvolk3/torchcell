---
id: sm66fkr139l2zifx2xnw0yz
title: Mineru4_vs_276_comparison
desc: ''
updated: 1796056982586
created: 1796056982586
---

## 2026.11.30 - MinerU 4.2.3 (advanced, standard) against the mirror's 2.7.6

Run: GPU 0, inside `unshare -rn` (loopback only, no outside network), one `ocr_pdfs` batch per tier over scratch copies in `$DATA_ROOT/tmp/scratch/mineru4-compare/<tier>/<key>/`. Batch wall time 141.4 s (advanced) and 118.2 s (standard) for the four papers; per-paper seconds below are the runner's, and the first paper's include loading the models. 2.7.6 was not re-run, so it has no time. Results: `experiments/database/results/mineru4_vs_276_comparison.{json,csv}`.

| paper (pages) | version | s | chars | tables | table rows | figures |
|---|---|---|---|---|---|---|
| Albert 2018 (39) | 2.7.6 | | 168,904 | 3 | 15 | 7 |
| | 4.2.3 advanced | 57.9 | 177,725 | 3 | 13 | 12 |
| | 4.2.3 standard | 50.9 | 177,924 | 3 | 15 | 20 |
| Teyssonniere 2024 (12) | 2.7.6 | | 74,101 | 0 | 0 | 5 |
| | 4.2.3 advanced | 35.0 | 84,795 | 0 | 0 | 12 |
| | 4.2.3 standard | 30.3 | 85,168 | 0 | 0 | 19 |
| Lenstra 2011 (14) | 2.7.6 | | 58,386 | 0 | 0 | 8 |
| | 4.2.3 advanced | 11.0 | 59,587 | 0 | 0 | 17 |
| | 4.2.3 standard | 6.6 | 60,503 | 0 | 0 | 27 |
| Gaisser 2024 (45) | 2.7.6 | | 149,026 | 42 | 274 | 26 |
| | 4.2.3 advanced | 31.1 | 141,496 | 47 | 288 | 24 |
| | 4.2.3 standard | 23.9 | 143,071 | 42 | 275 | 23 |

Tables are HTML tables plus markdown pipe tables (4.x writes a table without merged cells as a pipe table). Of the 465 numeric tokens in Gaisser's 2.7.6 tables, 460 reappear in the 4.2.3 tables in both tiers.

Concrete differences (measured):

- Gaisser Table 1: 2.7.6 merged cells (`24,000 45,000`, `5.3 10`); both 4.2.3 tiers give the six columns separately.
- Character fidelity against the PDF text layer (`pdftotext`): Gaisser's PDF has 208 micro signs (U+00B5) and 4 Greek mu (U+03BC). 2.7.6 wrote 8 / 82, advanced 117 / 92, standard 203 / 6. Non-ASCII characters beyond the text layer: 78 (2.7.6), 88 (advanced), 2 (standard).
- Advanced's 5 extra Gaisser tables are the Nature reporting-summary form fields (`Study description`, `Design type`, ...) rendered as tables. Standard broke one header (`Barcode combin | ations`) that advanced split correctly.
- 2.7.6 kept the running header `# Molecular Cell` as a heading 7 times in Lenstra; both 4.2.3 tiers have none. 2.7.6 merged two Gaisser headings (`# Experimental design Samples`); 4.2.3 separates them.

Tier chosen: `standard` (`ocr.DEFAULT_TIER`). Hypothesis (untested): standard keeps characters because, for born-digital pages, it takes text from the PDF's text layer and sends only tables, formulas and figures to the VLM.
