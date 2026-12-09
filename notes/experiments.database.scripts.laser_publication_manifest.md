---
id: ujlhs28f0w9498rfvr1jii1
title: Laser_publication_manifest
desc: ''
updated: 1796756595385
created: 1796756595386
---

## 2026.12.08 - Manifest of LASER Publications

Reads the pinned LASER release archive (`$DATA_ROOT/laser_release/master.zip`, sha256 checked on every run), parses each record file into a `LaserPublication`, and looks each DOI up in Europe PMC. Writes `experiments/database/results/laser/laser_publications.csv` and `laser_europepmc.json`. The 2014 directory writes `key="value"` and the 2015 directory `key = "value"`; both are parsed by splitting on the first `=`. Europe PMC answered a fraction of requests with a timeout or a 500, so a request is repeated up to five times and a DOI already in `laser_europepmc.json` is not requested again. Document: [[experiments.database.laser-publications]].
