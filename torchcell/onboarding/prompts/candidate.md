# Candidate

Candidate: **{row_name}**, primary paper doi `{doi}`, organism `{organism}`.
Worktree (your working directory, already on branch `{branch}`): `{worktree}`.
Citation key: `{citation_key}`. Paper and SI text (OCR): `{mirror_dir}`.
Raw-data mirror for this key: `{raw_dir}`.
Supplementary files: {supplements}
Scratch directory: `{scratch_dir}` (create it if absent). Every trial build,
download, clone and temporary file goes there. Write nothing under `/tmp`: it is
on the 70 GB root disk, and a full root stops slurm for every user of the machine.

