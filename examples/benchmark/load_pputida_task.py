# examples/benchmark/load_pputida_task.py
"""Load the *P. putida* isoprenol titer benchmark task with its splits. No model.

The task is one CRISPRi campaign of six design-build-test-learn cycles, and its
headline splits are the campaign's own forward rounds: test is a whole cycle and
the cycles after it are in no part at all. This prints what a model needs, the
samples, the guide targets, the titers, the pinned splits and the genome, then the
design-mean averaging the task is scored under.

Needs only ``pip install "torchcell>=1.9.2"``. Run it in an empty directory::

    python load_pputida_task.py

The dataset store is not on the download endpoint yet, so the first run builds it
from the publisher's files, which takes longer than a download and needs nothing
else. Leave ``TC_DATA_URL`` unset.
"""

from __future__ import annotations

import numpy as np

from torchcell.tasks import load_task
from torchcell.tasks.pputida import TASK_NAME, design_means

# The store and the genome files go under the current folder, or under DATA_ROOT
# when the environment sets it.
task = load_task(TASK_NAME)
print(f"\n{TASK_NAME}: {task.spec.title}")
print(f"  samples  {len(task):,} ({len(task.excluded):,} records set aside)")
print(f"  genes    task.genes {task.genes.shape}, first {task.genes[0].tolist()}")
print(f"  labels   task.y {task.y.shape} in ug/mL, first {task.y[:3, 0].tolist()}")

# task.samples carries the DBTL cycle of each culture and the construct it tests,
# which is what makes the forward rounds and the design means expressible.
print(f"  samples  columns {list(task.samples.columns)}")
print(f"  cycles   {task.samples['cycle'].value_counts().sort_index().to_dict()}")

# A new result goes on one of the recommended questions. Each ships twice: over
# all campaign cultures, and over the strains the proteomics filter keeps, under
# a "_qc" suffix. A split name alone does not identify a result; the revision is
# the other half. The rest of the splits still load and are not recommended.
recommended = task.recommended_splits or ()
print(f"  splits   {len(task.split_names)}, of which {len(recommended)} recommended")
print(f"  revision {task.splits_revision}")

# The protocol fits twice. Selection runs over the five folds, which cv_folds
# refuses to return unless they agree on train_and_val; then ONE fit on that set,
# which is what makes the reported model a single model, and one unlock_test.
folds = task.cv_folds("dbtl_r3_cv")
print(f"\n  dbtl_r3_cv: val sizes {[len(fold.val) for fold in folds]}")
split = folds[0]
x_train, y_train = task.genes[split.train], task.y[split.train]
print(f"  train    genes {x_train.shape}, labels {y_train.shape}")
print(f"  val      {len(split.val)} rows, selection fit")
print(f"  final    train_and_val {len(split.train_and_val)} rows, same for all five")
# split.test raises. For one final evaluation, and nothing else, call:
# test = split.unlock_test(reason="final evaluation of the model chosen on val")

# The same question over the QC-passing strains alone, testing the same cycle.
filtered = task.cv_folds("dbtl_r3_cv", "_qc")
print(f"  dbtl_r3_cv_qc: final {len(filtered[0].train_and_val)} rows")

# The headline metric averages observed and predicted titer within each design,
# because the campaign plates every design in triplicate.
indices = split.val
predicted = np.full(len(indices), float(y_train[:, 0].mean()))  # the train-mean null
observed_means, predicted_means, keys = design_means(task, indices, predicted)
print(f"  designs  {len(keys)} design-cycles over {len(indices)} cultures")
print(f"  first    {keys[0]}: observed {observed_means[0]:.1f} ug/mL")

# The genome the guide targets are written against: one entry per locus tag.
gene = task.genome[task.genes[0, 0]]
print(f"\n  genome   {task.spec.assembly_set}, {len(task.genome.gene_set):,} genes")
print(f"  {gene.id}: DNA {len(gene.seq):,} bp, protein {len(gene.protein.seq):,} aa")
print(f"    gene.seq[:30]          {str(gene.seq)[:30]}")
print(f"    gene.protein.seq[:30]  {str(gene.protein.seq)[:30]}")
