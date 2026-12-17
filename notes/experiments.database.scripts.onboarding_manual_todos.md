---
id: rngx4kosqfgpwsim8hqnjxi
title: Onboarding_manual_todos
desc: ''
updated: 1796677288460
created: 1796677288460
---

## 2026.12.07 - Manual to-do list for yeast and bacteria onboarding

`experiments/database/scripts/onboarding_manual_todos.py` builds the typeset list of every action only a person can take for dataset onboarding, for *S. cerevisiae*, *E. coli* and *P. putida*: `notes-tex/database/onboarding-manual-todos/onboarding-manual-todos.pdf`.

- **Curated source:** `experiments/database/results/onboarding_manual_todos.json`, one entry per (dataset, action), kinds `download`, `file_paper`, `strain_ruling`, `genome`, `decision`, `nothing_to_do`, `in_progress`. Shared strain rulings, genome sources and decisions are `groups`. The pipeline's blocker text is free prose, so this file, not the state, says WHAT the action is.
- **Cross-check:** the script reads every `state.json` under `$DATA_ROOT/torchcell-onboarding/`, the bacterial unserved table, the campaign list and `gh pr list`, and writes nothing while any blocked dataset, campaign dataset or bacterial row lacks an entry, an entry names an unknown dataset or disagrees with the state, or an entry is stale (a green PR or a finished run still listed as needing onboarding action, a paper now filed, a changed bacterial reason, a campaign dataset left blocked).
- **First version sources:** the four investigation reports of 2026-12-07 (`manual_findings.md`, `host_findings.md`, `nodata_findings.md`, `schema_late_findings.md`) and the schema duplication audit, all under `/scratch/projects/torchcell-scratch/torchcell-onboarding/`. Paper quotes were re-read against the mirrored `paper.md` lines before they went in.
- **Counts as of 2026-12-07** (script output): 149 datasets started (134 yeast, 6 *E. coli*, 9 *P. putida*), 13 bacterial rows not started; 58 open dataset PRs, 56 green; 59 datasets held up by a manual action (14 downloads, 8 Zotero filings, 17 strain rulings across 13 rulings, 9 genome deposits, 30 with an onboarding decision); 2 held only by a decision before landing; 17 with nothing to do; 36 in progress with no action.

Refresh after a campaign: run the script, fix each finding in the JSON (the docstring lists the edits), rerun until it exits 0, then `make tables`, `make`, `make check` and, by the owner, `make publish` in `notes-tex/database/onboarding-manual-todos/`.
