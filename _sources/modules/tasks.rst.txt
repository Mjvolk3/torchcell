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

One task, with three recommended questions. Each holds out a test set, deals the
rest into five cross-validation folds grouped by strain and stratified by DBTL
cycle, and ships in two flavors:

``dbtl_r<k>_cv<j>``, k 1 to 6
   Can the next round be predicted? Test is cycle *k*, the pool is cycles 0 to
   *k - 1*, and the cycles after *k* are in no part at all.

``gene_similarity_cv<j>``
   Can an unseen gene be placed? Test is every design, in any cycle, that knocks
   down a gene of a held-out protein cluster (MMseqs2, 30% identity).

``random_cv<j>``
   The in-distribution ceiling. Test is a fifth of the strains, held out whole.

A ``_qc`` suffix on any of them runs the same question over the strains the
campaign's proteomics filter keeps, with every other culture ``unused``; the test
set is the same rows in both flavors. :data:`RECOMMENDED_SPLITS` lists all 80 and
``task.recommended_splits`` serves the list.

The protocol fits twice. The selection fit runs on each fold's
:attr:`~torchcell.tasks.task.Split.train` and chooses on that fold's
:attr:`~torchcell.tasks.task.Split.val`;
:meth:`~torchcell.tasks.task.BenchmarkTask.cv_folds` returns the five. The final
fit, the model whose score is reported, is ONE fit on
:attr:`~torchcell.tasks.task.Split.train_and_val`, which is the same rows for all
five folds, followed by one call to
:meth:`~torchcell.tasks.task.Split.unlock_test`.

Forty-three LEGACY splits also ship (``design_random_s*``,
``dbtl_r<k>_temporal``, ``dbtl_r<k>_grouped``, ``screen_gene_similarity_s*``,
``screen_random_s*``, ``combo_lgo_<gene>``). They keep their exact membership so
results already reported against them still load, and they have no ``_qc`` twin.
A new result belongs on a recommended question. A score names the split, the
flavor and :data:`SPLITS_REVISION`.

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
