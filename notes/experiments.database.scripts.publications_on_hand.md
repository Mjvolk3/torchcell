---
id: nsvnblqgsn2vos4f4z6wspw
title: Publications_on_hand
desc: ''
updated: 1796779585826
created: 1796779585826
---

## 2026.12.08 - Publications of the SPELL and LASER lists already on hand

`experiments/database/scripts/publications_on_hand.py` matches the DOI of every row of
the SPELL manifest (603 studies) and the LASER manifest (456 record files) against two
places: the DOIs written in the loaders under `torchcell/datasets/` (280 distinct) and
the `doi` of each paper manifest under `$DATA_ROOT/torchcell-library/` (802 with a DOI).
It writes `experiments/database/results/publications_on_hand.csv`.

Result of the run on 2026.12.08:

| List | Rows | On hand | With a loader | Paper in the mirror |
|---|---|---|---|---|
| SPELL | 603 | 12 | 6 | 12 |
| LASER | 456 | 4 | 2 | 3 |

Both table generators read the file and shade those rows red, with a line under the
citation naming the loader or the mirror:
[[experiments.database.scripts.laser_publication_tables]] and
`experiments/015-spell/scripts/spell_publication_tables.py`.

The match is by DOI only. A loader that names its paper by another DOI, or by none, is
not found, and a loader existing does not say the dataset is in the served graph.
