---
id: f389qsfd0mxhjk6samn5ocy
title: Test_reocr
desc: ''
updated: 1796663370721
created: 1796663370721
---

## 2026.12.07 - Re-OCR request tests with slurm faked

`sbatch` and `squeue` go through a scripted `supplements.run_command`; a finished job is played by writing its variant ledger. Covers the exact `sbatch` command and variant name, refusals before submission, `refresh` (text found, job queued, job gone without text), `hold` (waits, then blocks once), the prompt note's citation line, `request_reocr` (reopen only on a lone `needs-reocr`, no second run in the same mode), and the job entry refusing to run outside slurm.
