---
id: rpez8tszaoi64nhwx5043va
title: Run_examples
desc: ''
updated: 1795570042459
created: 1795570042459
---

## 2026.11.24 - Example runner

Runs the four scripts of `examples/benchmark` one after the other in an empty directory and keeps their standard output under `experiments/050-ecoli-benchmark/results/examples/`. Run them one at a time: two scripts started together in one directory collide while downloading the same genome.

## 2026.12.10 - Examples select a ridge penalty on validation

The four example scripts now fit ridge at each penalty of the standard grid, print the validation Pearson of each, select the best on validation and score the test part once. Outputs re-recorded with torchcell 1.8.9 from PyPI.
