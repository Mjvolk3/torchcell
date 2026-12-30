---
id: hpxizxknzhaex8k7wmu8ahp
title: Task
desc: ''
updated: 1795561765215
created: 1795561765215
---

## 2026.11.24 - Task object and the test lock

`BenchmarkTask` holds samples, genes, labels, the excluded records and the genome. `Split.test` raises `TestSplitLocked`; `Split.unlock_test(reason)` returns the test indices and emits `TestSplitWarning`. `regression_metrics` gives Pearson, Spearman, R2, MSE and MAE per target; a constant prediction has an undefined correlation (nan).

## 2026.12.29 - A binary label: classification metrics beside the regression ones

`ecoli-gene-essentiality-baba2006` labels a gene 1 when no deletion strain of it could be
constructed, so a correlation is the wrong statistic. The task object was extended
additively rather than split in two:

- `TaskSpec.headline_metric` is `Literal["pearson", "auroc"]`, still defaulting to
  `"pearson"`, so every served spec keeps its meaning.
- `classification_metrics(y_true, y_pred)` returns AUROC, average precision and the
  Brier score per target, with the same nan handling as `regression_metrics`: a target
  with one class has an undefined AUROC and average precision but a defined Brier score.
  AUROC is the tie-corrected Mann-Whitney statistic from `scipy.stats.rankdata`, so tied
  scores give 0.5 rather than an arbitrary order; average precision sums over distinct
  scores, not over rows. Checked against `sklearn.metrics.roc_auc_score` and
  `average_precision_score` on six random cases including ties, agreeing to 1e-16.
  A label holding anything but 0, 1 or nan raises.
- `BenchmarkTask.score` dispatches on `spec.headline_metric`, so a caller scores a binary
  task the same way it scores a regression one.

Four more optional `TaskSpec` fields were added for the datasets of experiment 052:
`gene_namespace` (the namespace the perturbations carry), `records_assembly_set` (the
assembly the records name, when it differs from the genome the identifiers are in),
`condition_from` and `condition` (which measurement condition this task is about).
