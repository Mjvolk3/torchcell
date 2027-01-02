# torchcell/tasks/__init__.py
# [[torchcell.tasks.__init__]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/tasks/__init__.py
"""Standardized benchmark tasks: one dataset, its genome, its labels and pinned splits.

The short import a benchmark script uses::

    from torchcell.tasks import load_task

    task = load_task("ecoli-growth-rate-campos2018")
    split = task.split("random_s0")
    # features: your own array with one row per sample, in the order of task.genes
    x_train, y_train = features[split.train], task.y[split.train]

``split.test`` is locked: it raises until ``split.unlock_test(reason=...)`` is called,
and that call warns. The modules:

- :mod:`torchcell.tasks.splits`: the split functions (random, grouped, pair).
- :mod:`torchcell.tasks.task`: the task and split objects, the test lock, the metrics.
- :mod:`torchcell.tasks.leaderboard`: the public leaderboard of a task, as a table.
- :mod:`torchcell.tasks.ecoli`: the *E. coli* tasks and the helper functions that
  match a dataset's records to genes of its genome. Where one dataset measured every
  gene in several conditions, each condition is its own task.
- :mod:`torchcell.tasks.pputida`: the *P. putida* isoprenol production task, whose
  splits are the campaign's own forward design-build-test-learn rounds.
"""

import os

from torchcell.tasks.ecoli import ECOLI_TASKS
from torchcell.tasks.ecoli import load_task as _load_ecoli_task
from torchcell.tasks.leaderboard import leaderboard, leaderboard_tasks
from torchcell.tasks.pputida import PPUTIDA_TASKS
from torchcell.tasks.pputida import load_task as _load_pputida_task
from torchcell.tasks.task import (
    BenchmarkTask,
    Split,
    TaskSpec,
    TestSplitLocked,
    TestSplitWarning,
    classification_metrics,
    regression_metrics,
)

#: Every task, by name. A task's own module holds how it is built.
TASKS: dict[str, TaskSpec] = {**ECOLI_TASKS, **PPUTIDA_TASKS}


def load_task(name: str, root: str | None = None) -> BenchmarkTask:
    """The processed benchmark task ``name`` with its pinned splits.

    One import for every task: the name picks the module that builds it, so a
    benchmark script never has to know which organism a task is about.

    Args:
        name: A key of :data:`TASKS`.
        root: Dataset root; default ``$DATA_ROOT/data/torchcell/<slug>``.
            ``DATA_ROOT`` itself defaults to the current folder when the
            environment does not set it.

    Returns:
        The task; ``task.split(split_name)`` gives train and validation indices
        and a locked test part.

    Raises:
        KeyError: ``name`` is not a task; the message lists the task names.
    """
    # The loaders and the genome fetch read DATA_ROOT from the environment. A
    # script that never set it gets the current folder, so the one import is
    # enough to load a task in an empty directory.
    os.environ.setdefault("DATA_ROOT", ".")
    if name in ECOLI_TASKS:
        return _load_ecoli_task(name, root)
    if name in PPUTIDA_TASKS:
        return _load_pputida_task(name, root)
    raise KeyError(f"no task {name!r}; the tasks are {sorted(TASKS)}")


__all__ = [
    "ECOLI_TASKS",
    "PPUTIDA_TASKS",
    "TASKS",
    "BenchmarkTask",
    "Split",
    "TaskSpec",
    "TestSplitLocked",
    "TestSplitWarning",
    "classification_metrics",
    "leaderboard",
    "leaderboard_tasks",
    "load_task",
    "regression_metrics",
]
