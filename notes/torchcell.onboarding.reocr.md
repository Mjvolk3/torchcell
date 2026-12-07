---
id: 4jm8lp60hyotej1qtp33l82
title: Reocr
desc: ''
updated: 1796663277655
created: 1796663277655
---

## 2026.12.07 - Re-OCR into a versioned text when the OCR lost a value

Two datasets were blocked at review because the OCR text lost a value the loader needs, and `paper.md` / `si/*.md` can never be rewritten (loaders pin quotes by their sha256). This module adds a pipeline route that writes a second text beside the first.

- A stage that finds a lost value returns `blocked` with tag `needs-reocr` and one `ReocrRequest` per value (`file`, `page`, `lost_value`).
- The orchestrator (code, not the session) calls `request_reocr`: it submits one `sbatch --gres=gpu:1` job per file, running `python -m torchcell.onboarding.reocr KEY FILE --method ocr --dpi 300`, which calls `ocr_backfill.reocr_pdf` into `<key>/ocr/mineru-<version>-<tier>-<mode>-dpi<N>/`.
- With `needs-reocr` as the only tag, the stage is reopened (fresh session) and held `pending` by `hold` while the job runs. Once the variant ledger holds the entry, the session starts with `prompt_note` naming the file, its sha256 and the requests. With another tag the text is still made, but the stage stays blocked for the owner.
- A job that ends without text blocks the stage once (`ReocrRecord.surfaced`), with `needs-reocr`. A file already re-OCR'd in the default mode is not submitted again.
- By hand: `python -m torchcell.onboarding reocr --slug S --file F --page P --lost-value V [--mode] [--dpi] [--stage]` submits, records and reopens.

### Citing a quote from a versioned text

`SourcedValue(provenance=Provenance(source_uri="ocr/<variant>/paper.md", citation_key=KEY, sha256=<that file's sha256>, page="<page>"), quote=...)`. `SourcedValue.source_path` resolves `<library>/<KEY>/<source_uri>`, so `audit_sourced_value` checks the versioned file with no code change. The variant directory in `source_uri` names the MinerU version, tier, mode and DPI; its `versioned_ocr.json` holds the full processing record. Quotes already pinned to `paper.md` stay there.

### Measured defaults (slurm job 8660, one run per setting, standard tier)

| PDF | ocr DPI 200 | ocr DPI 300 | advanced auto DPI 200 |
|---|---|---|---|
| Boer 2010 `paper.pdf`, DBY11167 allele | recovered (`leu2 $\Delta$ 1`) | recovered | not run |
| Mulleder 2012 `si/si1.pdf` p5, nine CSM rows | lost (empty cells) | recovered | recovered (rewrites micro sign as Greek mu) |

So the default is `ocr` at DPI 300. Whether the DPI 200 loss on Mulleder repeats on a rerun is untested (one run).

### Real runs (2026-12-07)

- Job 8662: `boerGrowthlimitingIntracellularMetabolites2010/ocr/mineru-4.2.3-standard-ocr-dpi300/paper.md` (sha256 `23d2e419fec2eb7e2a03d4a66bb88586ac66f14ec6813380985a47c52bccb0b6`), line 43 holds `DBY11167 (MATa leu2 $\Delta$ 1)`; no byte 0x08 left. Similarity to `paper.md` 0.978.
- Job 8663: `mullederPrototrophicDeletionMutant2012/ocr/mineru-4.2.3-standard-ocr-dpi300/si/si1.md` (sha256 `d8c84548278b400896214a8e46845d7eaa544fad33574ac763293a4af21671c4`), line 48 holds the nine rows (50 L-arginine HCl, 80 L-aspartic Acid, 50 L-isoleucine, 50 L-lysine HCl, 20 L-methionine, 50 L-phenylalanine, 100 L-threonine, 50 L-tyrosine, 140 L-valine, all mg/l) and `MPBio 4550-122`. Similarity to `si/si1.md` 0.867, mostly markup (Supplementary Table 1 became a pipe table); `ocr` mode also misread reference 5's "grofit" as "profit".
- Every pre-existing file in both keys kept its sha256 except `manifest.json`, whose old entries re-serialize to the old sha256 with the variant's files appended.

Evidence: [[tests.torchcell.onboarding.test_reocr]].
