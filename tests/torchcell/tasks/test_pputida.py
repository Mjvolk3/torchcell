# tests/torchcell/tasks/test_pputida.py
# [[tests.torchcell.tasks.test_pputida]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/tasks/test_pputida.py
"""Tests for ``torchcell.tasks.pputida`` with a fake dataset and a fake genome.

No test opens a real dataset, reads ``DATA_ROOT`` or loads a genome. The fake
store writes the two preprocess tables the cycle join reads, and the fake genome
resolves three locus tags: ``PP_0001`` and ``PP_0002`` to themselves with
proteins, and ``PP_0003`` to itself with no protein.

The shipped split file is read through ``read_splits``, so its sha256, its row
count, its 43 split columns and the shape of one split of every family are pinned
to the file that ``build_splits.py`` wrote.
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
    SPLIT_SHA256,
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
#: Every split column of the shipped file, in the order build_splits writes them.
SPLIT_COLUMNS = [
    *(f"design_random_s{s}" for s in range(5)),
    *(
        f"dbtl_r{k}_{variant}"
        for k in range(1, 7)
        for variant in ("temporal", "grouped")
    ),
    *(f"screen_gene_similarity_s{s}" for s in range(5)),
    *(f"screen_random_s{s}" for s in range(5)),
    *(
        f"combo_lgo_{gene}"
        for gene in (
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
            "PP_4191",
            "PP_4192",
            "PP_4189",
        )
    ),
]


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
    assert len(columns) == 43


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
    assert len(strata) == 2082
    assert int(strata["novel_design"].sum()) == 1698
    round_three = strata[strata["split"] == "dbtl_r3_temporal"]
    assert int(round_three["novel_design"].sum()) == 9
    assert len(round_three) == 162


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
