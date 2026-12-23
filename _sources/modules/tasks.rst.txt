torchcell.tasks
===============

.. module:: torchcell.tasks

.. currentmodule:: torchcell.tasks

Standardized benchmark tasks. A task pins one dataset, the genome its records are written against, one label and a set of pinned train, validation and test splits. :func:`torchcell.tasks.load_task` is the one import a benchmark script needs, whichever organism the task is about; the test part of every split is locked until :meth:`~torchcell.tasks.task.Split.unlock_test` is called. The tasks, their splits, example scripts and baseline results are on the benchmark website.

.. contents:: Contents
    :local:

Task and split objects
----------------------

.. currentmodule:: torchcell.tasks.task

.. autosummary::
   :nosignatures:
   :toctree: ../generated
   :template: autosummary/class.rst

   TaskSpec
   BenchmarkTask
   Split
   TestSplitLocked
   TestSplitWarning

.. autosummary::
   :nosignatures:
   :toctree: ../generated

   regression_metrics

E. coli tasks
-------------

.. currentmodule:: torchcell.tasks.ecoli

.. autosummary::
   :nosignatures:
   :toctree: ../generated

   load_task
   build_task
   open_dataset
   match_records
   read_labels
   write_splits
   read_splits

P. putida task
--------------

One task, whose splits are the campaign's own forward design-build-test-learn
rounds: test is a whole DBTL cycle and the cycles after it are in no part at all.
The protocol fits twice: the selection fit on :attr:`~torchcell.tasks.task.Split.train`
chooses on :attr:`~torchcell.tasks.task.Split.val`, and the final fit, the model whose
score is reported, is on :attr:`~torchcell.tasks.task.Split.train_and_val`, those two
parts together.

.. currentmodule:: torchcell.tasks.pputida

.. autosummary::
   :nosignatures:
   :toctree: ../generated
   :template: autosummary/class.rst

   CampaignCulture

.. autosummary::
   :nosignatures:
   :toctree: ../generated

   load_task
   build_task
   match_records
   pass_filter_rows
   cycle_of_control
   design_means
   read_splits

Split functions
---------------

.. currentmodule:: torchcell.tasks.splits

.. autosummary::
   :nosignatures:
   :toctree: ../generated

   assign_groups
   random_split
   block_groups
   pair_parts
   pair_novelty
   part_sizes

Leaderboard
-----------

Reading a board needs no account and does not count against the submission quota.

.. currentmodule:: torchcell.tasks.leaderboard

.. autosummary::
   :nosignatures:
   :toctree: ../generated

   leaderboard
   leaderboard_tasks
