# tests/torchcell/tasks/test_task.py
# [[tests.torchcell.tasks.test_task]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/tasks/test_task.py
"""Pure tests for ``torchcell.tasks.task``: the split lock, the task object, the metrics.

Hand-computed metrics. Column 0: truth ``[1, 2, 3, 4]``, prediction ``[1, 3, 2, 4]``;
errors ``[0, -1, 1, 0]`` give MSE 0.5 and MAE 0.5; the truth's sum of squares about its
mean is 5, so R2 = 1 - 2/5 = 0.6; both deviation vectors have sum of squares 5 and
cross product 4, so Pearson = 0.8, and the ranks equal the values, so Spearman = 0.8.
Column 1: truth ``[nan, 1, 2, 3]``, prediction ``[100, 1, 2, 4]``; the nan row is left
out, errors ``[0, 0, -1]`` give MSE = MAE = 1/3; R2 = 1 - 1/2 = 0.5; deviations
``[-1, 0, 1]`` and ``[-4/3, -1/3, 5/3]`` give Pearson = 3 / sqrt(2 * 42/9) =
9 / sqrt(84); the ranks agree, so Spearman = 1.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from torchcell.tasks.task import (
    BenchmarkTask,
    Split,
    TaskSpec,
    TestSplitLocked,
    TestSplitWarning,
    classification_metrics,
    regression_metrics,
)

PARTS = np.array(["train", "val", "test", "train", "test", "val", "train"], dtype=str)


def make_spec() -> TaskSpec:
    return TaskSpec(
        name="toy-task",
        title="Toy task",
        dataset_slug="toy",
        dataset_module="toy.module",
        dataset_class="ToyDataset",
        assembly_set="toy_set",
        kind="single_gene",
        label="fitness",
        n_targets_note="1 target",
    )


def make_task(splits: pd.DataFrame | None) -> BenchmarkTask:
    samples = pd.DataFrame({"record_index": [0, 1, 2], "key": ["b1", "b2", "b3"]})
    return BenchmarkTask(
        spec=make_spec(),
        samples=samples,
        genes=np.array([["b1"], ["b2"], ["b3"]], dtype=str),
        y=np.array([[0.1], [0.2], [0.3]]),
        targets=["fitness"],
        excluded=pd.DataFrame(),
        genome=None,
        splits=splits,
    )


def test_task_spec_default_metric() -> None:
    spec = make_spec()
    assert spec.headline_metric == "pearson"
    assert spec.kind == "single_gene"


def test_split_train_and_val_exact() -> None:
    split = Split("toy-task", "random_s0", PARTS)
    np.testing.assert_array_equal(split.train, np.array([0, 3, 6]))
    np.testing.assert_array_equal(split.val, np.array([1, 5]))
    assert split.task == "toy-task"
    assert split.name == "random_s0"


def test_split_sizes_exact() -> None:
    assert Split("t", "s", PARTS).sizes() == {"train": 3, "val": 2, "test": 2}


def test_split_test_is_locked() -> None:
    split = Split("toy-task", "random_s0", PARTS)
    with pytest.raises(TestSplitLocked) as info:
        _ = split.test
    assert str(info.value) == (
        "the test part of toy-task/random_s0 is locked. Select models and "
        "hyperparameters on .val. For the one final evaluation call "
        "split.unlock_test(reason='...')."
    )
    assert issubclass(TestSplitLocked, RuntimeError)


def test_unlock_test_warns_and_returns_exact_indices() -> None:
    split = Split("toy-task", "random_s0", PARTS)
    with pytest.warns(TestSplitWarning) as record:
        test = split.unlock_test(reason="final evaluation")
    np.testing.assert_array_equal(test, np.array([2, 4]))
    assert len(record) == 1
    assert str(record[0].message) == (
        "TEST SPLIT UNLOCKED for toy-task/random_s0 (final evaluation). Do not fit, "
        "tune, select or early-stop on these samples; report one evaluation."
    )
    assert issubclass(TestSplitWarning, UserWarning)


@pytest.mark.parametrize("reason", ["", "   ", "\t\n"])
def test_unlock_test_rejects_empty_reason(reason: str) -> None:
    split = Split("toy-task", "random_s0", PARTS)
    with pytest.raises(ValueError, match=r"^unlock_test needs a non-empty reason$"):
        split.unlock_test(reason=reason)


def test_task_split_names_and_split() -> None:
    splits = pd.DataFrame(
        {"random_s0": ["train", "val", "test"], "position_s0": ["test", "train", "val"]}
    )
    task = make_task(splits)
    assert len(task) == 3
    assert task.split_names == ["random_s0", "position_s0"]
    split = task.split("position_s0")
    assert split.task == "toy-task"
    assert split.name == "position_s0"
    np.testing.assert_array_equal(split.train, np.array([1]))
    np.testing.assert_array_equal(split.val, np.array([2]))


def test_task_unknown_split_raises_key_error() -> None:
    task = make_task(pd.DataFrame({"random_s0": ["train", "val", "test"]}))
    with pytest.raises(KeyError) as info:
        task.split("nope")
    assert info.value.args[0] == "toy-task has no split 'nope': ['random_s0']"


def test_task_without_splits() -> None:
    task = make_task(None)
    assert task.split_names == []
    with pytest.raises(KeyError) as info:
        task.split("random_s0")
    assert info.value.args[0] == "toy-task has no split 'random_s0': []"


def cv_family(columns: dict[str, list[str]]) -> BenchmarkTask:
    """A task whose splits are exactly ``columns``, name to part of every row."""
    rows = len(next(iter(columns.values())))
    samples = pd.DataFrame(
        {"record_index": range(rows), "key": [f"b{i}" for i in range(rows)]}
    )
    return BenchmarkTask(
        spec=make_spec(),
        samples=samples,
        genes=np.array([["g"]] * rows, dtype=str),
        y=np.zeros((rows, 1)),
        targets=["fitness"],
        excluded=pd.DataFrame(),
        genome=None,
        splits=pd.DataFrame(columns),
    )


# Five folds over a pool of rows 0 to 4, with row 5 the test sample: fold j
# validates on row j - 1 and trains on the rest of the pool.
EVEN_FOLDS = {
    f"fam{fold + 1}": [
        "val" if row == fold else "train" if row < 5 else "test" for row in range(6)
    ]
    for fold in range(5)
}


def test_cv_folds_returns_five_splits_in_fold_order() -> None:
    folds = cv_family(EVEN_FOLDS).cv_folds("fam")
    assert [fold.name for fold in folds] == ["fam1", "fam2", "fam3", "fam4", "fam5"]
    assert [fold.val.tolist() for fold in folds] == [[0], [1], [2], [3], [4]]
    assert [fold.train.tolist() for fold in folds] == [
        [1, 2, 3, 4],
        [0, 2, 3, 4],
        [0, 1, 3, 4],
        [0, 1, 2, 4],
        [0, 1, 2, 3],
    ]


def test_cv_folds_agree_on_train_and_val_which_is_the_final_fit_set() -> None:
    folds = cv_family(EVEN_FOLDS).cv_folds("fam")
    for fold in folds:
        assert fold.train_and_val.tolist() == [0, 1, 2, 3, 4]
        assert fold.refit.tolist() == [0, 1, 2, 3, 4]


def test_cv_folds_raises_when_the_family_is_absent() -> None:
    with pytest.raises(KeyError) as info:
        cv_family(EVEN_FOLDS).cv_folds("other")
    assert info.value.args[0] == (
        "toy-task has no cross-validation family 'other': 5 of its 5 folds are "
        "absent (['other1', 'other2', 'other3', 'other4', 'other5'])"
    )


def test_cv_folds_raises_when_one_fold_is_absent() -> None:
    columns = {name: parts for name, parts in EVEN_FOLDS.items() if name != "fam4"}
    with pytest.raises(KeyError) as info:
        cv_family(columns).cv_folds("fam")
    assert info.value.args[0] == (
        "toy-task has no cross-validation family 'fam': 1 of its 5 folds are "
        "absent (['fam4'])"
    )


def test_cv_folds_reads_a_family_whose_suffix_follows_the_fold_number() -> None:
    columns = {f"{name}_qc": parts for name, parts in EVEN_FOLDS.items()}
    folds = cv_family(columns).cv_folds("fam", "_qc")
    assert [fold.name for fold in folds] == [
        "fam1_qc",
        "fam2_qc",
        "fam3_qc",
        "fam4_qc",
        "fam5_qc",
    ]
    assert [fold.val.tolist() for fold in folds] == [[0], [1], [2], [3], [4]]


def test_cv_folds_names_the_suffixed_family_it_cannot_find() -> None:
    with pytest.raises(KeyError) as info:
        cv_family(EVEN_FOLDS).cv_folds("fam", "_qc")
    assert info.value.args[0] == (
        "toy-task has no cross-validation family 'fam_qc': 5 of its 5 folds are "
        "absent (['fam1_qc', 'fam2_qc', 'fam3_qc', 'fam4_qc', 'fam5_qc'])"
    )


def test_cv_folds_raises_when_the_folds_fit_on_different_rows() -> None:
    columns = {name: list(parts) for name, parts in EVEN_FOLDS.items()}
    # Fold 3 drops row 4 out of its pool, so its final fit is a different model.
    columns["fam3"][4] = "unused"
    with pytest.raises(ValueError) as info:
        cv_family(columns).cv_folds("fam")
    assert str(info.value) == (
        "the 5 folds of 'fam' hold 2 different train_and_val sets, so one final "
        "fit cannot stand for all of them; they are not a cross-validation family"
    )


def test_splits_revision_defaults_to_none_and_is_carried_when_given() -> None:
    assert make_task(None).splits_revision is None
    task = BenchmarkTask(
        spec=make_spec(),
        samples=pd.DataFrame({"record_index": [0], "key": ["b1"]}),
        genes=np.array([["b1"]], dtype=str),
        y=np.array([[0.1]]),
        targets=["fitness"],
        excluded=pd.DataFrame(),
        genome=None,
        splits=pd.DataFrame({"random_s0": ["train"]}),
        splits_revision="2026-12-24-qc-filtered",
    )
    assert task.splits_revision == "2026-12-24-qc-filtered"


def test_regression_metrics_hand_computed() -> None:
    y_true = np.array([[1.0, np.nan], [2.0, 1.0], [3.0, 2.0], [4.0, 3.0]])
    y_pred = np.array([[1.0, 100.0], [3.0, 1.0], [2.0, 2.0], [4.0, 4.0]])
    out = regression_metrics(y_true, y_pred)
    assert sorted(out) == ["mae", "mse", "pearson", "r2", "spearman"]
    np.testing.assert_allclose(out["mse"], [0.5, 1 / 3])
    np.testing.assert_allclose(out["mae"], [0.5, 1 / 3])
    np.testing.assert_allclose(out["r2"], [0.6, 0.5])
    np.testing.assert_allclose(out["pearson"], [0.8, 9 / math.sqrt(84)])
    np.testing.assert_allclose(out["spearman"], [0.8, 1.0])


def test_regression_metrics_one_dimensional_input() -> None:
    out = regression_metrics(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 3, 2, 4]))
    np.testing.assert_allclose(out["pearson"], [0.8])
    np.testing.assert_allclose(out["mse"], [0.5])


def test_regression_metrics_constant_prediction_gives_nan_correlation() -> None:
    out = regression_metrics(np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 2.0]))
    assert np.isnan(out["pearson"][0])
    assert np.isnan(out["spearman"][0])
    # Errors [-1, 0, 1]: MSE 2/3, MAE 2/3, R2 = 1 - 2/2 = 0.
    np.testing.assert_allclose(out["mse"], [2 / 3])
    np.testing.assert_allclose(out["mae"], [2 / 3])
    np.testing.assert_allclose(out["r2"], [0.0])


def test_regression_metrics_constant_truth_gives_nan_r2_and_correlation() -> None:
    out = regression_metrics(np.array([5.0, 5.0, 5.0]), np.array([4.0, 5.0, 7.0]))
    assert np.isnan(out["r2"][0])
    assert np.isnan(out["pearson"][0])
    # Errors [1, 0, -2]: MSE 5/3, MAE 1.
    np.testing.assert_allclose(out["mse"], [5 / 3])
    np.testing.assert_allclose(out["mae"], [1.0])


def test_regression_metrics_two_measured_samples_give_nan_correlation() -> None:
    out = regression_metrics(np.array([np.nan, 1.0, 3.0]), np.array([0.0, 2.0, 3.0]))
    assert np.isnan(out["pearson"][0])
    assert np.isnan(out["spearman"][0])
    # Measured errors [-1, 0]: MSE 0.5, MAE 0.5; truth sum of squares 2, R2 0.5.
    np.testing.assert_allclose(out["mse"], [0.5])
    np.testing.assert_allclose(out["r2"], [0.5])


def test_regression_metrics_all_nan_target_is_all_nan() -> None:
    out = regression_metrics(np.array([np.nan, np.nan]), np.array([1.0, 2.0]))
    assert {name: bool(np.isnan(v[0])) for name, v in out.items()} == {
        "pearson": True,
        "spearman": True,
        "r2": True,
        "mse": True,
        "mae": True,
    }


def test_regression_metrics_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match=r"^shape mismatch: \(3, 1\) and \(2, 1\)$"):
        regression_metrics(np.zeros(3), np.zeros(2))
    with pytest.raises(ValueError, match=r"^shape mismatch: \(2, 2\) and \(2, 1\)$"):
        regression_metrics(np.zeros((2, 2)), np.zeros((2, 1)))


def test_score_is_nanmean_over_targets() -> None:
    task = make_task(None)
    y_true = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])
    y_pred = np.array([[1.0, 2.0], [3.0, 2.0], [2.0, 2.0], [4.0, 2.0]])
    out = task.score(y_true, y_pred)
    # Column 0 is the hand-computed case; column 1 is a constant prediction, whose
    # correlations are nan and drop out of the mean. Column 1 errors [-1, 0, 1, 2]:
    # MSE 6/4, MAE 1, R2 = 1 - 6/5.
    assert out["pearson"] == pytest.approx(0.8)
    assert out["spearman"] == pytest.approx(0.8)
    assert out["mse"] == pytest.approx((0.5 + 1.5) / 2)
    assert out["mae"] == pytest.approx((0.5 + 1.0) / 2)
    assert out["r2"] == pytest.approx((0.6 + (1 - 6 / 5)) / 2)


# --------------------------------------------------------------------------- #
# Classification metrics
#
# Hand-computed case: truth [0, 0, 1, 1], score [0.1, 0.4, 0.35, 0.8]. The two
# positives outrank the first negative and one of them outranks the second, so 3 of
# the 4 positive-negative pairs are ordered right and AUROC = 3/4. Taken in
# decreasing score: 0.8 (positive) gives precision 1 at recall 1/2, 0.4 (negative)
# precision 1/2 at recall 1/2, 0.35 (positive) precision 2/3 at recall 1, 0.1
# precision 1/2 at recall 1; average precision = 1/2 * 1 + 0 * 1/2 + 1/2 * 2/3 + 0 =
# 5/6. The squared errors are [0.01, 0.16, 0.4225, 0.04], so Brier = 0.158125.
# --------------------------------------------------------------------------- #
BINARY_TRUTH = np.array([0.0, 0.0, 1.0, 1.0])
BINARY_SCORE = np.array([0.1, 0.4, 0.35, 0.8])


def test_classification_metrics_hand_computed() -> None:
    out = classification_metrics(BINARY_TRUTH, BINARY_SCORE)
    assert sorted(out) == ["auroc", "average_precision", "brier"]
    np.testing.assert_allclose(out["auroc"], [0.75])
    np.testing.assert_allclose(out["average_precision"], [5 / 6])
    np.testing.assert_allclose(out["brier"], [0.158125])


def test_classification_metrics_reads_only_the_order_for_auroc() -> None:
    """Any increasing map of the scores gives the same AUROC and average precision."""
    out = classification_metrics(BINARY_TRUTH, BINARY_SCORE)
    rescaled = classification_metrics(BINARY_TRUTH, 7.0 * BINARY_SCORE - 3.0)
    np.testing.assert_allclose(out["auroc"], rescaled["auroc"])
    np.testing.assert_allclose(out["average_precision"], rescaled["average_precision"])
    # The Brier score does read the values, so it moves.
    assert out["brier"][0] != pytest.approx(rescaled["brier"][0])


def test_classification_metrics_ties_count_as_half_a_pair() -> None:
    """Two tied scores of opposite class are half an ordered pair, so AUROC is 0.5."""
    out = classification_metrics(
        np.array([0.0, 1.0, 0.0, 1.0]), np.array([0.5, 0.5, 0.5, 0.5])
    )
    np.testing.assert_allclose(out["auroc"], [0.5])
    # One threshold holds every sample: precision 1/2 at recall 1.
    np.testing.assert_allclose(out["average_precision"], [0.5])


def test_classification_metrics_perfect_and_reversed_scores() -> None:
    truth = np.array([0.0, 0.0, 1.0, 1.0])
    perfect = classification_metrics(truth, np.array([0.1, 0.2, 0.8, 0.9]))
    reversed_scores = classification_metrics(truth, np.array([0.9, 0.8, 0.2, 0.1]))
    np.testing.assert_allclose(perfect["auroc"], [1.0])
    np.testing.assert_allclose(perfect["average_precision"], [1.0])
    np.testing.assert_allclose(reversed_scores["auroc"], [0.0])
    # Reversed, the two negatives come first, so precision is 0 until the third
    # sample, then 1/3 at recall 1/2 and 1/2 at recall 1: 1/2 * 1/3 + 1/2 * 1/2.
    np.testing.assert_allclose(reversed_scores["average_precision"], [5 / 12])


def test_classification_metrics_nan_truth_is_left_out() -> None:
    out = classification_metrics(
        np.array([np.nan, 0.0, 1.0, 1.0]), np.array([100.0, 0.1, 0.2, 0.3])
    )
    np.testing.assert_allclose(out["auroc"], [1.0])
    np.testing.assert_allclose(out["average_precision"], [1.0])
    # Squared errors of the three measured rows: [0.01, 0.64, 0.49].
    np.testing.assert_allclose(out["brier"], [(0.01 + 0.64 + 0.49) / 3])


def test_classification_metrics_one_class_has_no_auroc_but_has_a_brier() -> None:
    out = classification_metrics(np.array([1.0, 1.0, 1.0]), np.array([0.2, 0.5, 0.9]))
    assert np.isnan(out["auroc"][0])
    assert np.isnan(out["average_precision"][0])
    np.testing.assert_allclose(out["brier"], [(0.64 + 0.25 + 0.01) / 3])


def test_classification_metrics_all_nan_target_is_all_nan() -> None:
    out = classification_metrics(np.array([np.nan, np.nan]), np.array([1.0, 2.0]))
    assert {name: bool(np.isnan(v[0])) for name, v in out.items()} == {
        "auroc": True,
        "average_precision": True,
        "brier": True,
    }


def test_classification_metrics_two_targets_are_scored_apart() -> None:
    truth = np.column_stack([BINARY_TRUTH, np.array([1.0, 1.0, 0.0, 0.0])])
    score = np.column_stack([BINARY_SCORE, BINARY_SCORE])
    out = classification_metrics(truth, score)
    np.testing.assert_allclose(out["auroc"], [0.75, 0.25])


def test_classification_metrics_rejects_a_label_that_is_not_binary() -> None:
    with pytest.raises(ValueError) as info:
        classification_metrics(np.array([0.0, 1.0, 2.0]), np.zeros(3))
    assert str(info.value) == ("a binary label holds values that are not 0 or 1: [2.0]")


def test_classification_metrics_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match=r"^shape mismatch: \(3, 1\) and \(2, 1\)$"):
        classification_metrics(np.zeros(3), np.zeros(2))


def test_score_of_a_binary_task_is_the_classification_metrics() -> None:
    """A task whose headline metric is AUROC is scored as a classification."""
    task = make_task(None)
    task.spec = make_spec().model_copy(
        update={"headline_metric": "auroc", "label": "is_essential"}
    )
    out = task.score(BINARY_TRUTH.reshape(-1, 1), BINARY_SCORE.reshape(-1, 1))
    assert sorted(out) == ["auroc", "average_precision", "brier"]
    assert out["auroc"] == pytest.approx(0.75)
    assert out["average_precision"] == pytest.approx(5 / 6)
    assert out["brier"] == pytest.approx(0.158125)
