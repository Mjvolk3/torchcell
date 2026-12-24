# tests/torchcell/tasks/test_pputida.py
# [[tests.torchcell.tasks.test_pputida]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/tasks/test_pputida.py
"""Tests for ``torchcell.tasks.pputida`` with a fake dataset and a fake genome.

No test opens a real dataset, reads ``DATA_ROOT`` or loads a genome. The fake
store writes the two preprocess tables the cycle join reads, and the fake genome
resolves three locus tags: ``PP_0001`` and ``PP_0002`` to themselves with
proteins, and ``PP_0003`` to itself with no protein.

The shipped split file is read through ``read_splits``, so its sha256, its row
count, its 131 split columns and the shape of one split of every family are
pinned to the file that ``build_splits.py`` wrote. Every family ships twice, once
over all campaign cultures and once over the QC-passing strains under a ``_qc``
suffix, except the two screen families, whose filtered flavor is dropped for
having 5 to 7 test designs.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import os
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from torchcell.sequence.genome.base import GeneNameResolution, GeneNameStatus
from torchcell.tasks import pputida
from torchcell.tasks.pputida import (
    CYCLE_CULTURES,
    LOCUS_TAG_RE,
    RECOMMENDED_FAMILIES,
    RECOMMENDED_SPLITS,
    SPLIT_SHA256,
    SPLITS_REVISION,
    TASK_NAME,
    CampaignCulture,
    design_means,
    match_records,
    pass_filter_rows,
    read_splits,
)
from torchcell.tasks.splits import TEST, TRAIN, UNUSED, VAL
from torchcell.tasks.task import BenchmarkTask, Split, TaskSpec

ASSEMBLY = "pputida_KT2440_ASM756v2"

#: The 16 genes carrying ten or more combination design-cycles over all cultures.
COMBO_GENES = (
    "PP_0368",
    "PP_0437",
    "PP_0528",
    "PP_0751",
    "PP_0812",
    "PP_0813",
    "PP_0814",
    "PP_0815",
    "PP_1317",
    "PP_1506",
    "PP_1769",
    "PP_2136",
    "PP_4120",
    "PP_4189",
    "PP_4191",
    "PP_4192",
)

#: The 43 splits the task shipped before the recommended families. They keep
#: their exact membership, which is what makes this revision additive, and they
#: have no ``_qc`` twin.
LEGACY_COLUMNS = [
    *(f"design_random_s{s}" for s in range(5)),
    *(
        f"dbtl_r{k}_{variant}"
        for k in range(1, 7)
        for variant in ("temporal", "grouped")
    ),
    *(f"screen_gene_similarity_s{s}" for s in range(5)),
    *(f"screen_random_s{s}" for s in range(5)),
    *(f"combo_lgo_{gene}" for gene in sorted(COMBO_GENES)),
]

#: Every split column of the shipped file: the 43 legacy, then the 80 recommended.
SPLIT_COLUMNS = LEGACY_COLUMNS + list(RECOMMENDED_SPLITS)


class FakeProtein:
    """A protein record: only ``seq`` is read."""

    def __init__(self, seq: str) -> None:
        """Hold the sequence."""
        self.seq = seq


class FakeGene:
    """A gene record: only ``protein`` is read."""

    def __init__(self, protein: FakeProtein | None) -> None:
        """Hold the protein, or None for a gene without one."""
        self.protein = protein


class FakeGenome:
    """Resolves the three locus tags the fake dataset perturbs."""

    ASSEMBLY_SET = ASSEMBLY

    def __init__(self) -> None:
        """Build the fake; ``PP_0003`` resolves but carries no protein."""
        self._genes = {
            "PP_0001": FakeGene(FakeProtein("MKV")),
            "PP_0002": FakeGene(FakeProtein("MAT")),
            "PP_0003": FakeGene(None),
        }

    def resolve_gene_name(self, name: str) -> GeneNameResolution:
        """Every fake tag resolves to itself as a current name."""
        return GeneNameResolution(
            input_name=name, status=GeneNameStatus.CURRENT, systematic_name=name
        )

    def __getitem__(self, locus: str) -> FakeGene:
        """The gene at ``locus``."""
        return self._genes[locus]


class FakeDataset:
    """Records of ``(targets, replicate_id, titer, control)``, with a store root."""

    def __init__(
        self, root: str, records: list[tuple[list[str], str, float, float]]
    ) -> None:
        """Wrap each tuple as a record with one CRISPRi perturbation per target."""
        self.root = root
        self._items = [
            {
                "experiment": {
                    "genotype": {
                        "perturbations": [
                            {
                                "systematic_gene_name": tag,
                                "perturbation_type": "crispr_interference",
                            }
                            for tag in targets
                        ]
                        + [
                            {
                                "systematic_gene_name": "AphA",
                                "perturbation_type": "heterologous_pathway",
                            }
                        ]
                    },
                    "phenotype": {"replicate_id": label, "titer": titer},
                },
                "reference": {"phenotype_reference": {"titer": control}},
            }
            for targets, label, titer, control in records
        ]
        self.gene_set = sorted({t for targets, _, _, _ in records for t in targets})

    def __len__(self) -> int:
        """Number of records."""
        return len(self._items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """The record at ``index``."""
        return self._items[index]


def write_store(tmp_path: Path, rows: list[dict[str, Any]], controls: list[Any]) -> str:
    """Write the two preprocess tables a store needs and return its root."""
    preprocess = tmp_path / "preprocess"
    preprocess.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(preprocess / "pass_filter.csv", index=False)
    pd.DataFrame(
        [
            {"cycle": cycle, "n_control_cultures": 3, "mean_titer_ug_per_ml": mean}
            for cycle, mean in controls
        ]
    ).to_csv(preprocess / "cycle_controls.csv", index=False)
    return str(tmp_path)


def filter_row(
    construct: str, cycle: int, replicate: str, passed: bool
) -> dict[str, Any]:
    """One pass-filter row, with the target count read off the construct."""
    return {
        "sheet": "Figure 4b",
        "construct": construct,
        "cycle": cycle,
        "replicate_id": replicate,
        "n_cultures_in_group": 3,
        "n_targets": construct.count("PP_"),
        "non_targeting_tokens": "",
        "passed_crispri_filter": passed,
    }


@pytest.fixture
def two_cycle_store(tmp_path: Path) -> tuple[FakeDataset, FakeGenome]:
    """A store whose two cycles share one replicate label, which forces the
    reference join: ``PP_0001-R1`` is released in cycle 0 and in cycle 1.
    """
    rows = [
        filter_row("PP_0001", 0, "PP_0001-R1", True),
        filter_row("PP_0001", 1, "PP_0001-R1", False),
        filter_row("PP_0002", 0, "PP_0002-R1", True),
    ]
    root = write_store(tmp_path, rows, [(0, 100.0), (1, 200.0)])
    dataset = FakeDataset(
        root,
        [
            (["PP_0001"], "PP_0001-R1", 10.0, 100.0),
            (["PP_0001"], "PP_0001-R1", 20.0, 200.0),
            (["PP_0002"], "PP_0002-R1", 30.0, 100.0),
            (["PP_0001", "PP_0002"], "panel row 1", 40.0, 500.0),
        ],
    )
    return dataset, FakeGenome()


def test_campaign_culture_targets_ignore_a_non_targeting_token() -> None:
    culture = CampaignCulture(
        construct_name="PP_1607_NT1",
        cycle=0,
        replicate_id="PP_1607_NT1-R1",
        n_targets=1,
        passed_crispri_filter=True,
    )
    assert culture.targets == ["PP_1607"]


def test_pass_filter_rows_reads_every_column(tmp_path: Path) -> None:
    root = write_store(
        tmp_path,
        [filter_row("PP_0001_PP_0002", 3, "PP_0001_PP_0002-R2", False)],
        [(3, 168.8314)],
    )
    rows = pass_filter_rows(FakeDataset(root, []))
    assert rows == [
        CampaignCulture(
            construct_name="PP_0001_PP_0002",
            cycle=3,
            replicate_id="PP_0001_PP_0002-R2",
            n_targets=2,
            passed_crispri_filter=False,
        )
    ]


def test_pass_filter_rows_raises_without_the_preprocess_table(tmp_path: Path) -> None:
    (tmp_path / "preprocess").mkdir()
    with pytest.raises(ValueError, match="DBTL cycle of a culture cannot be"):
        pass_filter_rows(FakeDataset(str(tmp_path), []))


def test_match_records_joins_the_cycle_and_sets_aside_the_panel(
    two_cycle_store: tuple[FakeDataset, FakeGenome], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pputida, "CYCLE_CULTURES", {0: 2, 1: 1})
    dataset, genome = two_cycle_store
    out = match_records(dataset, genome)
    assert out["cycle"].tolist() == [0, 1, 0, -1]
    assert out["construct"].tolist() == ["PP_0001", "PP_0001", "PP_0002", ""]
    assert out["passed_crispri_filter"].tolist() == [True, False, True, False]
    assert out["eligible"].tolist() == [True, True, True, False]
    assert out.loc[3, "exclusion_reason"] == (
        "a Source Data panel or induced culture, not a culture of the CRISPRi campaign"
    )


def test_match_records_excludes_a_target_without_a_protein(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pputida, "CYCLE_CULTURES", {0: 1})
    root = write_store(
        tmp_path, [filter_row("PP_0003", 0, "PP_0003-R1", True)], [(0, 100.0)]
    )
    dataset = FakeDataset(root, [(["PP_0003"], "PP_0003-R1", 5.0, 100.0)])
    out = match_records(dataset, FakeGenome())
    assert out["eligible"].tolist() == [False]
    assert out.loc[0, "exclusion_reason"] == (
        "a CRISPRi target has no protein sequence in the genome"
    )


def test_match_records_raises_when_the_join_is_not_one_to_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pputida, "CYCLE_CULTURES", {0: 1})
    root = write_store(
        tmp_path,
        [
            filter_row("PP_0001", 0, "PP_0001-R1", True),
            filter_row("PP_0001", 0, "PP_0001-R2", True),
        ],
        [(0, 100.0)],
    )
    dataset = FakeDataset(root, [(["PP_0001"], "PP_0001-R1", 10.0, 100.0)])
    with pytest.raises(ValueError, match="not\na one-to-one|one-to-one"):
        match_records(dataset, FakeGenome())


def test_match_records_raises_when_label_and_reference_disagree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pputida, "CYCLE_CULTURES", {0: 1})
    root = write_store(
        tmp_path,
        [filter_row("PP_0001", 0, "PP_0001-R1", True)],
        [(0, 100.0), (1, 200.0)],
    )
    dataset = FakeDataset(root, [(["PP_0001"], "PP_0001-R1", 10.0, 200.0)])
    with pytest.raises(ValueError, match="two statements of the cycle disagree"):
        match_records(dataset, FakeGenome())


def test_match_records_raises_on_a_changed_per_cycle_count(
    two_cycle_store: tuple[FakeDataset, FakeGenome], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pputida, "CYCLE_CULTURES", {0: 3, 1: 1})
    dataset, genome = two_cycle_store
    with pytest.raises(ValueError, match="do not match the released campaign"):
        match_records(dataset, genome)


def test_cycle_cultures_is_the_released_campaign() -> None:
    assert CYCLE_CULTURES == {0: 375, 1: 180, 2: 177, 3: 162, 4: 171, 5: 174, 6: 177}
    assert sum(CYCLE_CULTURES.values()) == 1416


def test_design_means_averages_each_design_within_its_cycle() -> None:
    samples = pd.DataFrame(
        {
            "record_index": [0, 1, 2, 3],
            "key": ["a", "b", "c", "d"],
            "construct": ["PP_0001", "PP_0001", "PP_0001", "PP_0002"],
            "cycle": [2, 2, 3, 2],
        }
    )
    spec = TaskSpec(
        name="toy",
        title="toy",
        dataset_slug="toy",
        dataset_module="toy",
        dataset_class="Toy",
        assembly_set=ASSEMBLY,
        kind="gene_combination",
        label="titer",
        n_targets_note="1 target",
    )
    task = BenchmarkTask(
        spec,
        samples,
        np.array([["PP_0001"], ["PP_0001"], ["PP_0001"], ["PP_0002"]], dtype=str),
        np.array([[10.0], [20.0], [50.0], [70.0]]),
        ["titer"],
        pd.DataFrame(),
        None,
    )
    observed, predicted, keys = design_means(
        task, np.array([0, 1, 2, 3]), np.array([1.0, 3.0, 9.0, 11.0])
    )
    assert keys == ["PP_0001@2", "PP_0001@3", "PP_0002@2"]
    assert observed.tolist() == [15.0, 50.0, 70.0]
    assert predicted.tolist() == [2.0, 9.0, 11.0]


def test_design_means_refuses_mismatched_lengths() -> None:
    samples = pd.DataFrame({"construct": ["PP_0001"], "cycle": [0]})
    spec = TaskSpec(
        name="toy",
        title="toy",
        dataset_slug="toy",
        dataset_module="toy",
        dataset_class="Toy",
        assembly_set=ASSEMBLY,
        kind="gene_combination",
        label="titer",
        n_targets_note="1 target",
    )
    task = BenchmarkTask(
        spec,
        samples,
        np.array([["PP_0001"]], dtype=str),
        np.array([[1.0]]),
        ["titer"],
        pd.DataFrame(),
        None,
    )
    with pytest.raises(ValueError, match="must be the same length"):
        design_means(task, np.array([0]), np.array([1.0, 2.0]))


def shipped_splits() -> pd.DataFrame:
    """The shipped split file, read through the sha256 check."""
    return read_splits(TASK_NAME)


def test_shipped_split_file_matches_its_pinned_sha256() -> None:
    data = (
        resources.files("torchcell.tasks").joinpath(f"data/{TASK_NAME}.splits.csv.gz")
    ).read_bytes()
    assert hashlib.sha256(data).hexdigest() == SPLIT_SHA256[TASK_NAME]
    frame = pd.read_csv(io.BytesIO(gzip.decompress(data)), dtype=str)
    assert len(frame) == 1416


def test_shipped_split_file_holds_every_split_once() -> None:
    columns = [c for c in shipped_splits().columns if c not in ("record_index", "key")]
    assert sorted(columns) == sorted(SPLIT_COLUMNS)
    assert len(columns) == 123
    assert len([c for c in columns if c.endswith("_qc")]) == 40
    assert len([c for c in columns if not c.endswith("_qc")]) == 83


def test_the_splits_revision_is_the_one_the_task_serves() -> None:
    assert SPLITS_REVISION == "2026-12-24-qc-filtered"


def test_the_recommended_set_is_three_questions_in_two_flavors() -> None:
    assert RECOMMENDED_FAMILIES == (
        "dbtl_r1_cv",
        "dbtl_r2_cv",
        "dbtl_r3_cv",
        "dbtl_r4_cv",
        "dbtl_r5_cv",
        "dbtl_r6_cv",
        "gene_similarity_cv",
        "random_cv",
    )
    assert len(RECOMMENDED_SPLITS) == 80
    assert RECOMMENDED_SPLITS[:2] == ("dbtl_r1_cv1", "dbtl_r1_cv2")
    assert RECOMMENDED_SPLITS[-2:] == ("random_cv4_qc", "random_cv5_qc")
    # No legacy split is recommended, and every recommended split is shipped.
    assert set(RECOMMENDED_SPLITS) & set(LEGACY_COLUMNS) == set()
    shipped = set(shipped_splits().columns)
    assert [name for name in RECOMMENDED_SPLITS if name not in shipped] == []


def test_no_legacy_family_has_a_filtered_flavor() -> None:
    # The _qc flavor is for the recommended questions only; a legacy split keeps
    # the exact rows it shipped with and gains no twin.
    shipped = set(shipped_splits().columns)
    assert [name for name in LEGACY_COLUMNS if f"{name}_qc" in shipped] == []


def test_the_qc_flavor_keeps_exactly_the_passing_cultures() -> None:
    # random_cv places every eligible culture of its flavor in a part, so its two
    # flavors count the campaign and the passing subset of it.
    frame = shipped_splits()
    assert int((frame["random_cv1"] != UNUSED).sum()) == 1416
    assert int((frame["random_cv1_qc"] != UNUSED).sum()) == 642


def test_no_qc_split_places_a_culture_the_filter_rejected() -> None:
    frame = shipped_splits()
    rejected = (frame["random_cv1_qc"] == UNUSED).to_numpy()
    assert int(rejected.sum()) == 774
    for column in [c for c in frame.columns if c.endswith("_qc")]:
        assert set(frame[column].to_numpy()[rejected]) == {UNUSED}, column


def test_every_legacy_split_keeps_the_membership_it_shipped_with() -> None:
    # The revision is additive: the 43 names the task shipped before it select
    # the same rows, which is why a result on one of them is still comparable.
    frame = shipped_splits()
    assert len(LEGACY_COLUMNS) == 43
    assert [name for name in LEGACY_COLUMNS if name not in frame.columns] == []
    counts = {name: frame[name].value_counts().to_dict() for name in LEGACY_COLUMNS}
    assert counts["dbtl_r6_temporal"] == {TRAIN: 1065, VAL: 174, TEST: 177}
    assert counts["design_random_s0"] == {TRAIN: 1134, VAL: 141, TEST: 141}
    assert counts["screen_gene_similarity_s0"] == {
        UNUSED: 1041,
        TRAIN: 300,
        VAL: 39,
        TEST: 36,
    }
    assert counts["combo_lgo_PP_2136"] == {TRAIN: 1191, VAL: 144, TEST: 78, UNUSED: 3}


def test_every_sample_key_is_a_replicate_label_and_a_cycle() -> None:
    frame = shipped_splits()
    cycles = sorted({int(key.rsplit("@", 1)[1]) for key in frame["key"]})
    assert cycles == [0, 1, 2, 3, 4, 5, 6]
    assert frame["key"].nunique() == 1416


def test_a_forward_round_tests_its_cycle_and_leaves_the_later_ones_unused() -> None:
    frame = shipped_splits()
    cycle = frame["key"].str.rsplit("@", n=1).str[1].astype(int)
    parts = frame["dbtl_r4_temporal"]
    assert parts[cycle == 4].tolist() == [TEST] * 171
    assert parts[cycle == 3].tolist() == [VAL] * 162
    assert set(parts[cycle < 3]) == {TRAIN}
    assert parts[cycle > 4].tolist() == [UNUSED] * 351


def test_the_two_variants_of_a_round_share_its_test_and_final_fit_sets() -> None:
    frame = shipped_splits()
    temporal = frame["dbtl_r5_temporal"]
    grouped = frame["dbtl_r5_grouped"]
    assert (temporal == TEST).tolist() == (grouped == TEST).tolist()
    assert (temporal == UNUSED).tolist() == (grouped == UNUSED).tolist()
    assert int((temporal == VAL).sum()) == 171
    assert int((grouped == VAL).sum()) == 219
    # The final fit reads train and validation together, so the variant decides
    # what is selected and never what the scored model is fit on.
    both = {part: part in (TRAIN, VAL) for part in (TRAIN, VAL, TEST, UNUSED)}
    assert temporal.map(both).tolist() == grouped.map(both).tolist()


def test_train_and_val_is_the_union_of_those_two_parts_and_refit_aliases_it() -> None:
    parts = shipped_splits()["dbtl_r5_temporal"].to_numpy().astype("<U6")
    split = Split(TASK_NAME, "dbtl_r5_temporal", parts)
    union = np.union1d(split.train, split.val)
    assert split.train_and_val.tolist() == union.tolist()
    assert split.refit.tolist() == union.tolist()
    assert len(split.train_and_val) == len(split.train) + len(split.val)
    assert len(np.intersect1d(split.train, split.val)) == 0


def test_the_committed_test_strata_cover_every_forward_round() -> None:
    strata = pd.read_csv(
        Path("experiments/048-pputida-isoprenol-cgt/results/dbtl_test_strata.csv")
    )
    assert len(strata) == 3549
    assert int(strata["novel_design"].sum()) == 2943
    assert strata["split"].nunique() == 24
    round_three = strata[strata["split"] == "dbtl_r3_temporal"]
    assert int(round_three["novel_design"].sum()) == 9
    assert len(round_three) == 162
    filtered = strata[strata["split"] == "dbtl_r3_cv1_qc"]
    assert len(filtered) == 60
    assert filtered["passed_crispri_filter"].tolist() == [True] * 60


def test_no_design_in_a_cycle_is_in_two_parts_of_one_split() -> None:
    frame = shipped_splits()
    cycle = frame["key"].str.rsplit("@", n=1).str[1]
    design = frame["key"].str.rsplit("-R", n=1).str[0] + "@" + cycle
    for column in [c for c in frame.columns if c not in ("record_index", "key")]:
        divided = frame.groupby(design)[column].nunique()
        assert int(divided.max()) == 1, column


def test_a_leave_gene_out_fold_holds_its_gene_out_of_training() -> None:
    frame = shipped_splits()
    parts = frame["combo_lgo_PP_2136"]
    carries = frame["key"].str.contains("PP_2136")
    assert set(parts[carries]) == {TEST, UNUSED}
    assert int((parts == TEST).sum()) == 78
    assert int((parts == UNUSED).sum()) == 3


def shipped_columns() -> pd.DataFrame:
    """Just the split columns of the shipped file, without the two key columns."""
    return shipped_splits().drop(columns=["record_index", "key"])


def shipped_task(splits: pd.DataFrame | None = None) -> BenchmarkTask:
    """A task carrying split columns, for reading a family through the API.

    Args:
        splits: The split columns to attach, for a test that needs a family
            the shipped file does not hold. Default: every shipped column.
    """
    frame = shipped_splits()
    columns = frame.drop(columns=["record_index", "key"]) if splits is None else splits
    samples = pd.DataFrame(
        {
            "record_index": frame["record_index"].astype(int),
            "key": frame["key"].astype(str),
            "construct": frame["key"].str.rsplit("-R", n=1).str[0],
            "cycle": frame["key"].str.rsplit("@", n=1).str[1].astype(int),
        }
    )
    spec = TaskSpec(
        name=TASK_NAME,
        title="shipped",
        dataset_slug="toy",
        dataset_module="toy",
        dataset_class="Toy",
        assembly_set=ASSEMBLY,
        kind="gene_combination",
        label="titer",
        n_targets_note="1 target",
    )
    return BenchmarkTask(
        spec,
        samples,
        np.zeros((len(frame), 1), dtype=str),
        np.zeros((len(frame), 1)),
        ["titer"],
        pd.DataFrame(),
        None,
        splits=columns,
        splits_revision=SPLITS_REVISION,
        recommended_splits=RECOMMENDED_SPLITS,
    )


#: The final-fit set of every recommended family, in cultures. For a round it is
#: every eligible culture of the cycles before the test cycle; for the other two
#: it is every eligible culture outside the held-out test set.
FINAL_FIT_CULTURES = {
    "": {
        "dbtl_r1_cv": 375,
        "dbtl_r2_cv": 555,
        "dbtl_r3_cv": 732,
        "dbtl_r4_cv": 894,
        "dbtl_r5_cv": 1065,
        "dbtl_r6_cv": 1239,
        "gene_similarity_cv": 1143,
        "random_cv": 1128,
    },
    "_qc": {
        "dbtl_r1_cv": 216,
        "dbtl_r2_cv": 309,
        "dbtl_r3_cv": 345,
        "dbtl_r4_cv": 405,
        "dbtl_r5_cv": 471,
        "dbtl_r6_cv": 597,
        "gene_similarity_cv": 534,
        "random_cv": 498,
    },
}

#: The test part of every recommended family, in cultures.
TEST_CULTURES = {
    "": {
        "dbtl_r1_cv": 180,
        "dbtl_r2_cv": 177,
        "dbtl_r3_cv": 162,
        "dbtl_r4_cv": 171,
        "dbtl_r5_cv": 174,
        "dbtl_r6_cv": 177,
        "gene_similarity_cv": 273,
        "random_cv": 288,
    },
    "_qc": {
        "dbtl_r1_cv": 93,
        "dbtl_r2_cv": 36,
        "dbtl_r3_cv": 60,
        "dbtl_r4_cv": 66,
        "dbtl_r5_cv": 126,
        "dbtl_r6_cv": 45,
        "gene_similarity_cv": 108,
        "random_cv": 144,
    },
}


@pytest.mark.parametrize("flavor", ["", "_qc"])
@pytest.mark.parametrize("base", RECOMMENDED_FAMILIES)
def test_the_five_folds_share_one_final_fit_set(base: str, flavor: str) -> None:
    # split.train_and_val is the set the ONE reported fit reads, so the five
    # folds agreeing about it is what makes a single final model well defined.
    folds = shipped_task().cv_folds(base, flavor)
    first = folds[0].train_and_val.tolist()
    for fold in folds:
        assert fold.train_and_val.tolist() == first
        assert fold.refit.tolist() == first
    assert len(first) == FINAL_FIT_CULTURES[flavor][base]


@pytest.mark.parametrize("flavor", ["", "_qc"])
@pytest.mark.parametrize("base", RECOMMENDED_FAMILIES)
def test_the_five_folds_share_one_test_part(base: str, flavor: str) -> None:
    frame = shipped_splits()
    tested = [
        set(
            np.flatnonzero((frame[f"{base}{fold}{flavor}"] == TEST).to_numpy()).tolist()
        )
        for fold in range(1, 6)
    ]
    assert tested[1:] == tested[:-1]
    assert len(tested[0]) == TEST_CULTURES[flavor][base]


@pytest.mark.parametrize("flavor", ["", "_qc"])
@pytest.mark.parametrize("base", RECOMMENDED_FAMILIES)
def test_the_five_validation_parts_partition_the_pool(base: str, flavor: str) -> None:
    folds = shipped_task().cv_folds(base, flavor)
    pool = set(folds[0].train_and_val.tolist())
    parts = [set(fold.val.tolist()) for fold in folds]
    assert sum(len(part) for part in parts) == len(pool)
    assert set().union(*parts) == pool
    for left in range(len(parts)):
        for right in range(left + 1, len(parts)):
            assert parts[left] & parts[right] == set()


@pytest.mark.parametrize("flavor", ["", "_qc"])
@pytest.mark.parametrize("base", RECOMMENDED_FAMILIES)
def test_no_construct_straddles_two_folds(base: str, flavor: str) -> None:
    frame = shipped_splits()
    construct = frame["key"].str.rsplit("-R", n=1).str[0].to_numpy()
    fold_of: dict[str, set[int]] = {}
    for index in range(1, 6):
        parts = frame[f"{base}{index}{flavor}"].to_numpy()
        for row in np.flatnonzero(parts == VAL):
            fold_of.setdefault(str(construct[row]), set()).add(index)
    assert [name for name, folds in fold_of.items() if len(folds) > 1] == []
    assert len(fold_of) > 0


@pytest.mark.parametrize("base", RECOMMENDED_FAMILIES)
def test_every_placed_sample_of_a_qc_family_passed_the_filter(base: str) -> None:
    frame = shipped_splits()
    rejected = (frame["random_cv1_qc"] == UNUSED).to_numpy()
    for index in range(1, 6):
        parts = frame[f"{base}{index}_qc"].to_numpy()
        for part in (TRAIN, VAL, TEST):
            assert not rejected[parts == part].any(), f"{base}{index}_qc {part}"


@pytest.mark.parametrize("flavor", ["", "_qc"])
@pytest.mark.parametrize("round_k", [1, 2, 3, 4, 5, 6])
def test_a_cv_round_tests_its_own_cycle_and_leaves_the_later_ones_unused(
    round_k: int, flavor: str
) -> None:
    frame = shipped_splits()
    cycle = frame["key"].str.rsplit("@", n=1).str[1].astype(int).to_numpy()
    # Cycles after the test cycle are data the lab did not have; round 6 is the
    # last cycle, so it has none and the count below is 0.
    after = sum(CYCLE_CULTURES[c] for c in range(round_k + 1, 7))
    for index in range(1, 6):
        parts = frame[f"dbtl_r{round_k}_cv{index}{flavor}"].to_numpy()
        assert set(cycle[parts == TEST].tolist()) == {round_k}
        assert parts[cycle > round_k].tolist() == [UNUSED] * after


@pytest.mark.parametrize("flavor", ["", "_qc"])
def test_the_similarity_family_fits_on_no_held_out_gene(flavor: str) -> None:
    # The held-out genes are recorded in the summary table, which is where a
    # result reads them from, so the test reads them from there too.
    table = pd.read_csv(
        Path("experiments/048-pputida-isoprenol-cgt/results/splits_summary.csv")
    )
    rows = table[table["family"] == "gene_similarity_cv"]
    held = set(str(rows["held_out_genes"].iloc[0]).split("|"))
    assert len(held) == 22
    assert "PP_2136" in held
    # A sample's key is "<construct>-R<n>@<cycle>", and the construct's PP_ tokens
    # are its CRISPRi targets, which is how LOCUS_TAG_RE reads them in the loader.
    frame = shipped_splits()
    carries = np.array(
        [bool(set(LOCUS_TAG_RE.findall(str(key))) & held) for key in frame["key"]]
    )
    assert int(carries.sum()) == 273
    for index in range(1, 6):
        parts = frame[f"gene_similarity_cv{index}{flavor}"].to_numpy()
        fitted = (parts == TRAIN) | (parts == VAL)
        assert not (fitted & carries).any(), f"gene_similarity_cv{index}{flavor}"
        assert carries[parts == TEST].all()


@pytest.mark.parametrize("flavor", ["", "_qc"])
def test_the_random_family_holds_out_a_fifth_of_the_strains(flavor: str) -> None:
    frame = shipped_splits()
    design = (
        frame["key"].str.rsplit("-R", n=1).str[0]
        + "@"
        + frame["key"].str.rsplit("@", n=1).str[1]
    ).to_numpy()
    parts = frame[f"random_cv1{flavor}"].to_numpy()
    tested = len(set(design[parts == TEST].tolist()))
    placed = len(set(design[parts != UNUSED].tolist()))
    assert tested == {"": 93, "_qc": 45}[flavor]
    assert placed == {"": 465, "_qc": 208}[flavor]
    # A fifth of the design-cycles, which is what "20% of strains" has to mean
    # once a strain measured in two cycles is held out of both.
    assert tested == pytest.approx(placed / 5, abs=4)


def test_cv_folds_returns_the_five_folds_in_order() -> None:
    folds = shipped_task().cv_folds("dbtl_r6_cv", "_qc")
    assert [fold.name for fold in folds] == [
        "dbtl_r6_cv1_qc",
        "dbtl_r6_cv2_qc",
        "dbtl_r6_cv3_qc",
        "dbtl_r6_cv4_qc",
        "dbtl_r6_cv5_qc",
    ]
    assert [len(fold.val) for fold in folds] == [129, 126, 114, 114, 114]
    assert [fold.task for fold in folds] == [TASK_NAME] * 5


def test_a_task_serves_its_revision_and_its_recommended_splits() -> None:
    task = shipped_task()
    assert task.splits_revision == "2026-12-24-qc-filtered"
    assert task.recommended_splits == RECOMMENDED_SPLITS
    assert len(task.split_names) == 123
    # The legacy splits still load; they are simply not recommended.
    assert "dbtl_r3_temporal" in task.split_names
    assert "dbtl_r3_temporal" not in (task.recommended_splits or ())


def test_cv_folds_raises_on_a_base_name_that_is_not_a_family() -> None:
    with pytest.raises(KeyError) as info:
        shipped_task().cv_folds("dbtl_r9_cv")
    assert info.value.args[0] == (
        f"{TASK_NAME} has no cross-validation family 'dbtl_r9_cv': 5 of its 5 "
        "folds are absent (['dbtl_r9_cv1', 'dbtl_r9_cv2', 'dbtl_r9_cv3', "
        "'dbtl_r9_cv4', 'dbtl_r9_cv5'])"
    )


def test_cv_folds_raises_when_a_fold_of_the_family_is_missing() -> None:
    columns = shipped_columns().drop(columns=["dbtl_r6_cv3", "dbtl_r6_cv4"])
    with pytest.raises(KeyError) as info:
        shipped_task(columns).cv_folds("dbtl_r6_cv")
    assert info.value.args[0] == (
        f"{TASK_NAME} has no cross-validation family 'dbtl_r6_cv': 2 of its 5 "
        "folds are absent (['dbtl_r6_cv3', 'dbtl_r6_cv4'])"
    )


def test_cv_folds_refuses_a_family_whose_folds_fit_on_different_rows() -> None:
    # dbtl_r6_cv1 and dbtl_r5_cv1 are both real splits, but they pool different
    # cycles, so renaming one into the other's family must not pass the check.
    columns = shipped_columns()
    columns = columns.assign(dbtl_r6_cv3=columns["dbtl_r5_cv3"])
    with pytest.raises(ValueError) as info:
        shipped_task(columns).cv_folds("dbtl_r6_cv")
    assert str(info.value) == (
        "the 5 folds of 'dbtl_r6_cv' hold 2 different train_and_val sets, so one "
        "final fit cannot stand for all of them; they are not a cross-validation "
        "family"
    )


def test_the_screen_splits_cover_cycle_zero_only() -> None:
    frame = shipped_splits()
    cycle = frame["key"].str.rsplit("@", n=1).str[1].astype(int)
    parts = frame["screen_gene_similarity_s0"]
    assert parts[cycle > 0].tolist() == [UNUSED] * 1041
    assert parts[cycle == 0].value_counts().to_dict() == {TRAIN: 300, VAL: 39, TEST: 36}


def test_load_task_defaults_data_root_to_the_current_folder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torchcell.tasks as tasks

    seen: dict[str, str] = {}
    loaded: Any = object()

    def fake(name: str, root: str | None) -> Any:
        seen["DATA_ROOT"] = os.environ["DATA_ROOT"]
        return loaded

    monkeypatch.setattr(tasks, "_load_pputida_task", fake)
    monkeypatch.delenv("DATA_ROOT", raising=False)
    assert tasks.load_task(TASK_NAME) is loaded
    assert seen["DATA_ROOT"] == "."


def test_load_task_keeps_a_data_root_the_environment_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torchcell.tasks as tasks

    seen: dict[str, str] = {}
    loaded: Any = object()

    def fake(name: str, root: str | None) -> Any:
        seen["DATA_ROOT"] = os.environ["DATA_ROOT"]
        return loaded

    monkeypatch.setattr(tasks, "_load_pputida_task", fake)
    monkeypatch.setenv("DATA_ROOT", "/fake/root")
    assert tasks.load_task(TASK_NAME) is loaded
    assert seen["DATA_ROOT"] == "/fake/root"
