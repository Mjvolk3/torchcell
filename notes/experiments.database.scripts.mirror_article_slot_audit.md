---
id: uefy3zka3btpbexa9amm12y
title: Mirror_article_slot_audit
desc: ''
updated: 1796797907257
created: 1796797907257
---

## 2026.12.09 - Supplements in the article slot of the literature mirror

Script: `experiments/database/scripts/mirror_article_slot_audit.py`. Read-only over `$DATA_ROOT/torchcell-library/` and over the group library (one paged read of its attachments for their titles). Outputs: `experiments/database/results/mirror_article_slot_audit.json` and `.csv`.

Three signals per key: a supplement heading in the first five non-blank lines of `paper.md`; a manifest record under `si/` whose Zotero source attachment is titled "Full Text PDF"; a `paper.pdf` whose Zotero source attachment is a supplement under `zotero._is_si_attachment` (the rule with the Science `sm` / `som` tokens, [[torchcell.literature.zotero]]).

Measured on 2026-12-09, before the Lee key was repaired: 1,020 key directories, 889 with a `paper.md`, 891 manifests read, 584 PDF attachments in the group library, 2 keys flagged.

| key | heading | full text in `si/` | `paper.pdf` attachment | article sits at |
|---|---|---|---|---|
| `leeMappingCellularResponse2014` | "# Supplementary Materials for" | yes, `si/si2.pdf` (`8RWWPSFH`) | `lee.sm.v2` (`BHWSNAU4`) | `si/si2.pdf` |
| `hillenmeyerChemicalGenomicPortrait2008` | "# Supporting Online Material for" | no (the article attachment `YRYJLZ8X` is titled by its filename, not "Full Text PDF") | `hillenmeyer.som` (`XTV9UEMJ`) | `si/si1.pdf` |

The Lee key was repaired the same day ([[experiments.database.scripts.lee2014_article_slot_repair]]); a rerun of this script now flags Hillenmeyer only. The Hillenmeyer key was not touched: it has the same fault and two PDFs, so the same swap would fix it, and it waits for the owner's word.

A wider scan of the first eight non-blank lines of every `paper.md` for "suppl", "supporting", "appendix" or "online material" found no further supplement title page; its other hits are article prose and the ACS "Supporting Information" banner of four articles (not measured by this script, run once by hand).
