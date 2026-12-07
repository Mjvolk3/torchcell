---
id: czl0x3vth8mxm127g25q8ra
title: Evidence
desc: ''
updated: 1796664084564
created: 1796664084564
---

## 2026.12.07 - Evidence sweep before the gate

### Why

A single gate session could end a dataset with `no-per-record-data`. The re-check of 20 such verdicts (`$DATA_ROOT/torchcell-onboarding/investigation_2026-12-07/nodata_findings.md`) found 3 wrong: Si 2017 had a 6,272-row table in the mirror, Handfield 2013's data sat behind a dead lab URL the Internet Archive kept, and Liu 2021's screen was in YeastPhenome at our loader's pin. Code now runs a deterministic sweep first and the gate prompt carries it.

### What the sweep does

- **Census** of every file the library manifest lists under `si/` and `data/` and every file the raw manifest lists: kind, bytes, each sheet's rows, columns, numeric columns, flag (true/false, yes/no) columns and header row; an archive's member list (zip directory or tar listing, never unpacked). Over 300 MB a table or tar is skipped and said. A file that fails is recorded with its error type; the others still run.
- **Accession scan** of `paper.md` and `si/*.md` (GEO, ArrayExpress, ENA/SRA/BioProject, CNGB, PRIDE, MetaboLights, Zenodo, figshare, Dryad, OSF, GitHub) and every other URL, with file, line and context (`data` when the line or its heading talks about data, `reference` under a references heading).
- **Liveness**: HEAD, then a 1 KB ranged GET when HEAD is refused; a dead or refused URL is looked up in the Wayback availability API (503/504 retried 3 times). Citation, journal and shared-resource hosts are not checked.
- **Sizing**: GEO series through the HTTPS view of the NCBI FTP tree (`acc.cgi` answers scripted clients with a captcha, measured 2026-12-07); ENA/SRA projects through the portal `filereport` (runs, FASTQ bytes, strategies).
- **Aggregator**: PMID from `load_doi_to_pmid` (the cache is not on main) else NCBI esearch; `Datasets/<pmid>/` in `yeastphenome/yp-data` at the loader's `YP_PIN` (GitHub contents API); whether `SCREENS` serves it, read from the loader source as text. SPELL is not checked: the README bundle of PR #1478 is not on main.
- **Row check**: the row's first author and year against the mirror's citation key.
- One `Fetcher` spaces requests 0.5 s apart, sends a generic User-Agent and stops at 150 s per candidate; a URL past the budget is `unchecked`, never dead.

### Leads and the gate

A **lead** is: a table sheet with at least `LEAD_MIN_ROWS = 100` data rows and one numeric or flag column; a table code could not read; an archive holding a table; a GEO series that exists; an ENA/SRA project that answers; a named ArrayExpress, PRIDE, MetaboLights or CNGB accession; a live or archived Zenodo, figshare, Dryad, OSF or GitHub deposit; a live or archived URL in a data sentence that points below its host; a YeastPhenome directory.

Where it runs: the orchestrator calls `ensure_evidence` right before a fresh gate session (`Context.evidence`). It sweeps again when the sha256 of the library and raw manifests changed (a manual deposit, a raw retrieval) or the saved sweep is 7 days old, and saves `$DATA_ROOT/torchcell-onboarding/<slug>/evidence.json`. `Stage.prompt` appends `render(...)` to the gate prompt: counts first, then one line per lead.

The gate audit is `stages.audit_gate_leads`: `audit_gate`, then, for a `blocked` outcome tagged `no-per-record-data`, every lead whose id (`EV3`) or name is absent from the blockers. Open leads return a `CheckResult(ask_session=True)`; the orchestrator sends the message back into the same session once. If the next outcome still leaves leads open, they join the blockers (tag `needs-owner-decision`) and the stage ends blocked, so it never loops.

### Measured on the 20 investigated datasets

Script: `experiments/database/scripts/onboarding_evidence_sweep_eval.py`, run 2026-12-07 on GilaHyper against the real mirrors read-only; outputs in `$DATA_ROOT/torchcell-onboarding/investigation_2026-12-07/sweep_eval/` (`<slug>.json`, `<slug>.prompt.md`, `summary.json`). Wall time is one sequential run, network included.

| slug | leads | by kind | files | accessions | URLs | row check | wall s |
|---|---|---|---|---|---|---|---|
| ambroset2014 | 1 | url 1 | 10 | 0 | 2 | MISMATCH | 6.9 |
| bao2018 | 3 | table 1, deposit 1, url 1 | 8 | 1 | 2 | ok | 2.4 |
| blount2018 | 1 | deposit 1 | 7 | 1 | 15 | ok | 8.2 |
| costello2020 | 0 | - | 1 | 0 | 87 | MISMATCH | 2.7 |
| ehrenreich2010 | 0 | - | 4 | 0 | 1 | ok | 2.2 |
| foss2007 | 0 | - | 2 | 0 | 1 | ok | 0.7 |
| galardini2019 | 8 | table 3, deposit 3, url 1, aggregator 1 | 6 | 3 | 3 | ok | 6.6 |
| handfield2013 | 1 | url 1 | 13 | 0 | 1 | ok | 2.3 |
| hillenmeyer2010 | 1 | url 1 | 2 | 0 | 10 | ok | 1.7 |
| ho2009 | 2 | table 2 | 7 | 0 | 5 | ok | 3.4 |
| lenstra2011 | 6 | table 2, deposit 4 | 5 | 4 | 0 | ok | 2.5 |
| lian2017 | 0 | - | 2 | 0 | 3 | ok | 0.7 |
| liti2009 | 1 | deposit 1 | 3 | 1 | 7 | ok | 28.4 |
| liu2021 | 2 | deposit 1, aggregator 1 | 2 | 1 | 12 | ok | 4.4 |
| si2017 | 5 | table 3, deposit 1, url 1 | 7 | 1 | 7 | ok | 5.2 |
| sousa2013 | 0 | - | 1 | 0 | 1 | MISMATCH | 0.7 |
| trikka2015 | 0 | - | 3 | 0 | 7 | ok | 4.6 |
| yue2017 | 16 | table 4, deposit 9, url 3 | 12 | 9 | 31 | ok | 21.3 |
| zackrisson2016 | 1 | deposit 1 | 38 | 1 | 5 | ok | 2.2 |
| zhang2022 | 4 | table 1, deposit 3 | 7 | 4 | 11 | ok | 9.4 |

- The three leads the investigation found by hand are all surfaced: si2017 EV2 `si/si3.xlsx` ("a. Frequency of all parts", 6,271 data rows, 10 numeric columns); handfield2013 EV1, the moseslab URL, dead (HTTP 404) and archived 2025-08-12; liu2021 EV2 `yp-data Datasets/34645498`, NOT in the loader's SCREENS.
- 52 leads in total, median 1 per dataset (0 for 7 datasets, 16 for yue2017, a genome-assembly paper with 9 deposits); no URL was left unchecked; median wall 3.4 s, maximum 28.4 s (liti2009, slow Sanger hosts), 116.5 s for all 20.
- Row check flags 3 rows: ambroset2014 (key `breunig...2014`) and sousa2013 (key `pena...2013`), the two the investigation found, plus costello2020, whose paper's first author is Maren Wehrs (`paper.md` line 9). It does not catch the two genome-content rows (liti2009, yue2017), whose authors match: that is a phenotype-scope mismatch, not an author one.
- Remaining noise, by inspection: software repositories (smartdenovo, picard, vcflib) and reference-genome download URLs are leads, which a session rules out in one line each.

## 2026.12.07 - Aggregators skipped for bacteria

YeastPhenome and SPELL hold S. cerevisiae screens only. For an E. coli or P. putida
candidate `aggregator_check` resolves the PMID and records `skipped` instead of
querying `yeastphenome/yp-data`; the rendered sweep says "aggregators: YeastPhenome and
SPELL hold S. cerevisiae screens only; not looked up for <organism>" rather than
reporting an absence nobody looked for, and no aggregator lead is derived.
