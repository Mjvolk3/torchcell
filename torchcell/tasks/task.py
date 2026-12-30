# torchcell/tasks/task.py
# [[torchcell.tasks.task]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/tasks/task.py
"""The benchmark task object, its splits, the locked test part and the metrics."""

from __future__ import annotations

import warnings
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import BaseModel
from scipy.stats import rankdata

from torchcell.tasks.splits import CV_FOLDS, TEST, TRAIN, UNUSED, VAL

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]


class TestSplitLocked(RuntimeError):
    """Raised when the test part of a split is read before it is unlocked."""

    __test__ = False  # not a pytest class


class TestSplitWarning(UserWarning):
    """Emitted every time the test part of a split is unlocked."""

    __test__ = False  # not a pytest class


class TaskSpec(BaseModel):
    """What one benchmark task is: the dataset, the genome, the label and the metric.

    Attributes:
        name: The task name passed to ``load_task``.
        title: A one-line title for people.
        dataset_slug: Directory name of the dataset's store.
        dataset_module: Module that defines the dataset class.
        dataset_class: Name of the dataset class.
        assembly_set: Id of the genome assembly the records are written against.
        kind: ``single_gene`` (a sample deletes one gene), ``gene_pair`` (two), or
            ``gene_combination`` (one to several genes, perturbed together).
        label: Field of a record's phenotype that holds the label.
        n_targets_note: How many targets a sample has and what one target is.
        headline_metric: The metric results are reported by. ``pearson`` for a
            regression task and ``auroc`` for a task whose label is binary, which
            is also what :meth:`BenchmarkTask.score` reports.
        gene_namespace: The namespace the stored gene identifiers are in
            (``perturbation.gene_namespace``), or ``None`` for a task that does not
            check it. It is what says which genome an identifier belongs to, and a
            dataset can hold identifiers of one namespace while its records name
            another assembly: Baba 2006 growth yield releases MG1655 b-numbers for
            Keio strains whose records name BW25113.
        records_assembly_set: The assembly set the dataset's records name, when it
            differs from :attr:`assembly_set`; ``None`` when they are the same.
        condition_from: Where the condition of a record is read, for a dataset that
            measured each gene in several conditions. ``screen_id`` is the
            phenotype's screen, ``media_base_and_duration`` the base medium and the
            incubation time of the environment. ``None`` for a dataset with one
            condition.
        condition: The one condition this task is about, as
            :func:`torchcell.tasks.ecoli.condition_of` spells it. A record measured
            in another condition is not a sample of this task.
    """

    name: str
    title: str
    dataset_slug: str
    dataset_module: str
    dataset_class: str
    assembly_set: str
    kind: Literal["single_gene", "gene_pair", "gene_combination"]
    label: str
    n_targets_note: str
    headline_metric: Literal["pearson", "auroc"] = "pearson"
    gene_namespace: str | None = None
    records_assembly_set: str | None = None
    condition_from: Literal["screen_id", "media_base_and_duration"] | None = None
    condition: str | None = None


class Split:
    """One named split of a task: row indices of train and validation, test locked.

    ``train`` and ``val`` are arrays of row indices into the task's samples. ``test``
    raises :class:`TestSplitLocked`. ``unlock_test`` returns the test indices and warns:
    the test part is for one final evaluation of a model that was chosen on validation,
    and a script that calls it says so in ``reason``.
    """

    def __init__(self, task: str, name: str, parts: npt.NDArray[np.str_]) -> None:
        """Hold the part of every sample under one split.

        Args:
            task: Name of the task (a string, not the task object).
            name: Name of the split.
            parts: ``"train"``, ``"val"`` or ``"test"`` for every sample of the task.
        """
        self.task = task
        self.name = name
        self._parts = parts

    @property
    def train(self) -> IntArray:
        """Row indices of the training samples."""
        return np.flatnonzero(self._parts == TRAIN)

    @property
    def val(self) -> IntArray:
        """Row indices of the validation samples."""
        return np.flatnonzero(self._parts == VAL)

    @property
    def test(self) -> IntArray:
        """Locked. Call ``unlock_test(reason=...)`` for the test indices."""
        raise TestSplitLocked(
            f"the test part of {self.task}/{self.name} is locked. Select models and "
            "hyperparameters on .val. For the one final evaluation call "
            "split.unlock_test(reason='...')."
        )

    def unlock_test(self, reason: str) -> IntArray:
        """Row indices of the test samples, with a warning.

        Args:
            reason: Why this script reads the test part (for example ``"final
                evaluation of the model selected on validation"``). Required and not
                empty; it is repeated in the warning.

        Returns:
            Row indices of the test samples.

        Raises:
            ValueError: ``reason`` is empty.
        """
        if not reason.strip():
            raise ValueError("unlock_test needs a non-empty reason")
        warnings.warn(
            f"TEST SPLIT UNLOCKED for {self.task}/{self.name} ({reason}). Do not fit, "
            "tune, select or early-stop on these samples; report one evaluation.",
            TestSplitWarning,
            stacklevel=2,
        )
        return np.flatnonzero(self._parts == TEST)

    @property
    def train_and_val(self) -> IntArray:
        """Row indices of ``train`` and ``val`` together, sorted.

        NOT another part. A split assigns a sample to ``train``, ``val`` or
        ``test``, or to none of them (``unused``), and every index returned here
        is already in ``train`` or in ``val``.

        Some protocols fit twice. The *selection fit* is on ``train`` and picks
        the hyperparameters and the stopping epoch on ``val``; the *final fit*,
        the model whose test score is reported, is on train and validation
        together, because a lab predicting its next round would use every sample
        it had measured. The *P. putida* forward rounds are scored that way. The
        *E. coli* tasks fit once, on ``train``, so for them using this set
        instead is a choice the script makes rather than the one the task asks
        for.
        """
        return np.flatnonzero((self._parts == TRAIN) | (self._parts == VAL))

    @property
    def refit(self) -> IntArray:
        """The earlier name of :attr:`train_and_val`, kept for scripts using it.

        It named the step rather than the rows, and nothing else in the
        benchmark spoke of a refit set, so the plainer name is the one the task
        pages and the examples use.
        """
        return self.train_and_val

    @property
    def unused(self) -> IntArray:
        """Row indices this split places in no part.

        Not an error and not a dropped sample: a forward round is defined over
        the data a lab held at one point in time, so the cycles after its test
        cycle are outside the round, and samples outside the campaign the split
        is about are outside every round.
        """
        return np.flatnonzero(self._parts == UNUSED)

    def sizes(self) -> dict[str, int]:
        """Number of samples in train, validation and test."""
        return {part: int((self._parts == part).sum()) for part in (TRAIN, VAL, TEST)}


class BenchmarkTask:
    """A processed benchmark task: samples, genes, labels, genome and pinned splits.

    Attributes:
        spec: The task definition.
        samples: One row per benchmark sample, in label order. Columns include
            ``record_index`` (the row of the source dataset) and ``key`` (the locus
            tag, or two joined by ``|``).
        genes: Locus tags of the perturbed genes, shape ``(n_samples, 1)`` for a
            single-gene task and ``(n_samples, 2)`` for a gene-pair task.
        y: Labels, shape ``(n_samples, n_targets)``; ``nan`` where a target was not
            measured for a sample.
        targets: Name of each label column.
        excluded: Records of the source dataset that are not benchmark samples, each
            with its ``exclusion_reason``. Nothing is dropped without a row here.
        genome: The genome the records are written against.
        splits_revision: Which revision of the pinned split file is attached, or
            ``None`` for a task whose splits have only ever meant one thing. A
            split family is named for the question it asks, so its name can
            outlive a change to the rows under it; where that has happened, the
            revision is the rest of the answer to "which split" and a result
            reports both.
        recommended_splits: The splits a NEW result should be reported on, or
            ``None`` where every split of the task is equally recommended. A
            task that has outgrown a split keeps it, so that results already
            reported against it still load; this list is how it says which
            splits those are not.
    """

    def __init__(
        self,
        spec: TaskSpec,
        samples: pd.DataFrame,
        genes: npt.NDArray[np.str_],
        y: FloatArray,
        targets: list[str],
        excluded: pd.DataFrame,
        genome: Any,
        splits: pd.DataFrame | None = None,
        splits_revision: str | None = None,
        recommended_splits: tuple[str, ...] | None = None,
    ) -> None:
        """Assemble a task; ``splits`` has one column of parts per split name."""
        self.spec = spec
        self.samples = samples
        self.genes = genes
        self.y = y
        self.targets = targets
        self.excluded = excluded
        self.genome = genome
        self._splits = splits
        self.splits_revision = splits_revision
        self.recommended_splits = recommended_splits

    def __len__(self) -> int:
        """Number of benchmark samples."""
        return len(self.samples)

    @property
    def split_names(self) -> list[str]:
        """Names of the pinned splits."""
        if self._splits is None:
            return []
        return [str(c) for c in self._splits.columns]

    def split(self, name: str) -> Split:
        """The pinned split ``name``."""
        if self._splits is None or name not in self._splits.columns:
            raise KeyError(
                f"{self.spec.name} has no split {name!r}: {self.split_names}"
            )
        return Split(self.spec.name, name, self._splits[name].to_numpy(dtype=str))

    def cv_folds(self, base: str, suffix: str = "") -> list[Split]:
        """The cross-validation family: the splits ``<base>1<suffix>`` to ``<base>5``.

        A family is :data:`torchcell.tasks.splits.CV_FOLDS` splits over ONE pool
        of samples. Each one validates on a different fifth of that pool and
        trains on the other four fifths, so the five agree on which samples are
        fit at all and differ only in which of them are selected on. The
        protocol is two steps:

        1. SELECT over the folds. Fit every candidate configuration on each
           fold's ``train``, score it on that fold's ``val``, and read one
           number per configuration off the five.
        2. FIT ONCE, with the configuration step 1 chose, on
           ``split.train_and_val``, which is the whole pool and is the same
           rows for every fold. Then call ``unlock_test`` once and report that
           one evaluation.

        Step 2 is only valid when the five folds really do share one
        ``train_and_val`` set, so that is what this checks before returning
        them: a family whose folds disagree about it has five different final
        fits and no single model to report.

        Args:
            base: The family's name up to the fold number, ``"dbtl_r6_cv"`` for
                the splits ``dbtl_r6_cv1`` to ``dbtl_r6_cv5``.
            suffix: What follows the fold number, when a task qualifies a split
                after it rather than before. The *P. putida* task marks the
                flavor of a family there, so its filtered round 6 is
                ``cv_folds("dbtl_r6_cv", "_qc")`` for ``dbtl_r6_cv1_qc`` to
                ``dbtl_r6_cv5_qc``.

        Returns:
            The five splits of the family, fold 1 first.

        Raises:
            KeyError: One or more of the five fold names is not a split of this
                task; the message names the absent ones.
            ValueError: The folds do not share one ``train_and_val`` set.
        """
        names = [f"{base}{fold}{suffix}" for fold in range(1, CV_FOLDS + 1)]
        absent = [name for name in names if name not in self.split_names]
        if absent:
            raise KeyError(
                f"{self.spec.name} has no cross-validation family "
                f"{base + suffix!r}: {len(absent)} of its {CV_FOLDS} folds are "
                f"absent ({absent})"
            )
        folds = [self.split(name) for name in names]
        pools = {tuple(fold.train_and_val.tolist()) for fold in folds}
        if len(pools) != 1:
            raise ValueError(
                f"the {CV_FOLDS} folds of {base + suffix!r} hold {len(pools)} "
                "different train_and_val sets, so one final fit cannot stand for "
                "all of them; they are not a cross-validation family"
            )
        return folds

    def score(self, y_true: FloatArray, y_pred: FloatArray) -> dict[str, float]:
        """Mean over targets of each metric of this task's kind.

        A task whose ``headline_metric`` is ``pearson`` is scored by
        :func:`regression_metrics` and one whose ``headline_metric`` is ``auroc`` by
        :func:`classification_metrics`. A target whose metric is ``nan`` (for example
        the correlation of a constant prediction, or a target with no negative
        sample) is left out of that metric's mean.

        Args:
            y_true: True labels, ``(n_samples, n_targets)``.
            y_pred: Predictions of the same shape. For a classification task they
                are scores, higher meaning more likely positive, on any scale.

        Returns:
            ``pearson``, ``spearman``, ``r2``, ``mse`` and ``mae`` for a regression
            task; ``auroc``, ``average_precision`` and ``brier`` for a
            classification task. Each is one number.
        """
        metrics = (
            classification_metrics(y_true, y_pred)
            if self.spec.headline_metric == "auroc"
            else regression_metrics(y_true, y_pred)
        )
        return {k: float(np.nanmean(v)) for k, v in metrics.items()}


def regression_metrics(y_true: FloatArray, y_pred: FloatArray) -> dict[str, FloatArray]:
    """Pearson, Spearman, R2, MSE and MAE of each target column.

    A sample whose true value is ``nan`` is left out of that target. A target with no
    measured sample gets ``nan`` for every metric. A target whose true values do not
    vary gets ``nan`` for R2 and the correlations, and a target with fewer than three
    measured samples or a constant prediction gets ``nan`` for the correlations. A prediction is treated as constant when its
    standard deviation is below 1e-9 of its largest magnitude (or of 1), so the
    rounding noise of a constant model is not scored as a correlation.

    Args:
        y_true: True labels, ``(n_samples, n_targets)`` or ``(n_samples,)``.
        y_pred: Predictions of the same shape.

    Returns:
        Metric name to an array with one value per target.
    """
    truth = np.asarray(y_true, dtype=np.float64).reshape(len(y_true), -1)
    pred = np.asarray(y_pred, dtype=np.float64).reshape(len(y_pred), -1)
    if truth.shape != pred.shape:
        raise ValueError(f"shape mismatch: {truth.shape} and {pred.shape}")
    n_targets = truth.shape[1]
    out: dict[str, FloatArray] = {
        name: np.full(n_targets, np.nan, dtype=np.float64)
        for name in ("pearson", "spearman", "r2", "mse", "mae")
    }
    for j in range(n_targets):
        keep = ~np.isnan(truth[:, j])
        t, p = truth[keep, j], pred[keep, j]
        if len(t) == 0:
            continue
        error = t - p
        out["mse"][j] = float(np.mean(error**2))
        out["mae"][j] = float(np.mean(np.abs(error)))
        variance = float(np.sum((t - t.mean()) ** 2))
        if variance > 0:
            out["r2"][j] = 1.0 - float(np.sum(error**2)) / variance
        spread = float(np.std(p))
        if (
            len(t) >= 3
            and variance > 0
            and spread > 1e-9 * max(1.0, float(np.abs(p).max()))
        ):
            out["pearson"][j] = float(np.corrcoef(t, p)[0, 1])
            out["spearman"][j] = float(np.corrcoef(rankdata(t), rankdata(p))[0, 1])
    return out


def classification_metrics(
    y_true: FloatArray, y_pred: FloatArray
) -> dict[str, FloatArray]:
    """AUROC, average precision and Brier score of each binary target column.

    A sample whose true value is ``nan`` is left out of that target. A target whose
    measured samples are all positive or all negative gets ``nan`` for AUROC and for
    average precision, because neither is defined without both classes; its Brier
    score is still defined and reported.

    The predictions are scores, higher meaning more likely positive, on any scale.
    AUROC and average precision read only their order, so a least-squares fit on a
    0/1 label can be scored by them directly. The Brier score reads their value: it
    is the mean squared error against the 0/1 label, which is the Brier score when a
    prediction is a probability, and a prediction outside ``[0, 1]`` is not clipped.

    Args:
        y_true: True labels, ``(n_samples, n_targets)`` or ``(n_samples,)``. Every
            measured value is 0 or 1.
        y_pred: Prediction scores of the same shape.

    Returns:
        Metric name to an array with one value per target: ``auroc``,
        ``average_precision`` and ``brier``.

    Raises:
        ValueError: The shapes differ, or a measured true value is not 0 or 1.
    """
    truth = np.asarray(y_true, dtype=np.float64).reshape(len(y_true), -1)
    score = np.asarray(y_pred, dtype=np.float64).reshape(len(y_pred), -1)
    if truth.shape != score.shape:
        raise ValueError(f"shape mismatch: {truth.shape} and {score.shape}")
    measured = truth[~np.isnan(truth)]
    if not np.all((measured == 0) | (measured == 1)):
        other = sorted(set(measured[(measured != 0) & (measured != 1)].tolist()))[:5]
        raise ValueError(f"a binary label holds values that are not 0 or 1: {other}")
    n_targets = truth.shape[1]
    out: dict[str, FloatArray] = {
        name: np.full(n_targets, np.nan, dtype=np.float64)
        for name in ("auroc", "average_precision", "brier")
    }
    for j in range(n_targets):
        keep = ~np.isnan(truth[:, j])
        t, p = truth[keep, j], score[keep, j]
        if len(t) == 0:
            continue
        out["brier"][j] = float(np.mean((t - p) ** 2))
        positive = t == 1
        n_positive = int(positive.sum())
        n_negative = len(t) - n_positive
        if n_positive == 0 or n_negative == 0:
            continue
        ranks = rankdata(p)
        out["auroc"][j] = float(
            (ranks[positive].sum() - n_positive * (n_positive + 1) / 2)
            / (n_positive * n_negative)
        )
        # Average precision: the precision at every distinct score, weighted by the
        # recall it adds. Samples are taken in decreasing score, and tied scores are
        # one threshold, so the order within a tie does not move the number.
        order = np.argsort(-p, kind="stable")
        ordered, sorted_score = t[order], p[order]
        cut = np.append(np.flatnonzero(np.diff(sorted_score)), len(ordered) - 1)
        true_positive = np.cumsum(ordered)[cut]
        predicted_positive = (cut + 1).astype(np.float64)
        recall = true_positive / n_positive
        out["average_precision"][j] = float(
            np.sum(np.diff(recall, prepend=0.0) * (true_positive / predicted_positive))
        )
    return out
