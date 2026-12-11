# tests/torchcell/adapters/test_kaplan2009_adapter.py
# [[tests.torchcell.adapters.test_kaplan2009_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_kaplan2009_adapter.py
"""``torchcell.adapters.kaplan2009_adapter``: the confs it loads and the nodes it adds.

The adapter classes add no builder of their own; what they add is the conf each loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness.expected_conf``: an
MNase phenotype, no perturbation nodes (every record is an unperturbed strain) and no
environment perturbation. The ``mnase nucleosome occupancy phenotype`` and ``mnase
mapped fragment phenotype`` node classes are new with this dataset, so their
properties are pinned here on hand-built phenotypes and on the references' typed gaps.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest

import torchcell.adapters.kaplan2009_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.kaplan2009_adapter import (
    MnaseMappedFragmentKaplan2009Adapter,
    MnaseNucleosomeOccupancyKaplan2009Adapter,
)
from torchcell.datamodels.schema import (
    MappedFragmentBlock,
    MnaseMappedFragmentPhenotype,
    MnaseNucleosomeOccupancyPhenotype,
    OccupancyRun,
)
from torchcell.datasets.scerevisiae import kaplan2009 as k
from torchcell.datasets.scerevisiae.kaplan2009 import (
    MnaseMappedFragmentKaplan2009Dataset,
    MnaseNucleosomeOccupancyKaplan2009Dataset,
)

OCCUPANCY = "mnase nucleosome occupancy phenotype"
FRAGMENT = "mnase mapped fragment phenotype"

_INIT_CASES = [
    AdapterCase(
        MnaseNucleosomeOccupancyKaplan2009Adapter,
        "mnase_nucleosome_occupancy_kaplan2009_adapter.yaml",
        Shape(OCCUPANCY, perturbation=False),
        MnaseNucleosomeOccupancyKaplan2009Dataset,
    ),
    AdapterCase(
        MnaseMappedFragmentKaplan2009Adapter,
        "mnase_mapped_fragment_kaplan2009_adapter.yaml",
        Shape(FRAGMENT, perturbation=False),
        MnaseMappedFragmentKaplan2009Dataset,
    ),
]

_YPD_TRACK = k.RELEASED_TRACKS[1]
_IN_VITRO_REPLICATE = k.RELEASED_REPLICATES[0]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    Each conf holds 14 node and 12 edge methods (the MNase phenotype; a genotype with
    no perturbation node; no environment perturbation; memory_reduction_factor 1.0 on
    every chunked method), checked against the dataset ``dataset_adapter_map`` pairs
    the adapter with.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)


def _track() -> MnaseNucleosomeOccupancyPhenotype:
    return k.track_phenotype(
        _YPD_TRACK,
        [
            OccupancyRun(chromosome="1", start=1191, end=1193, values=[0.5, -0.25, 0]),
            OccupancyRun(chromosome="2", start=7, end=7, values=[1.5]),
        ],
    )


def _replicate() -> MnaseMappedFragmentPhenotype:
    return k.fragment_phenotype(
        _IN_VITRO_REPLICATE,
        [
            MappedFragmentBlock(
                chromosome="1", starts=[1191, 1500], ends=[1337, 1354], amounts=[1, 3]
            )
        ],
    )


def test_the_occupancy_properties_name_the_track_and_leave_its_values_off() -> None:
    properties = CellAdapter._mnase_nucleosome_occupancy_properties(_track())
    assert properties == {
        "graph_level": "global",
        "label_name": "occupancy",
        "label_statistic_name": None,
        "genome_build": k.released_genome_build().model_dump_json(),
        "chromatin_preparations": ["native", "formaldehyde_crosslinked"],
        "track_ref": '{"tier":"raw","key":"kaplanDNAencodedNucleosomeOrganization2009",'
        '"path":"geo/GSM351492_YPD_normalized.tab.gz","member":null,"sha256":'
        '"305b2bc46bd6e9edbb49e8778af36d20e29c7bf6f180ff359c7350eccf2d4220",'
        '"bytes":44045784,"media_type":"application/gzip"}',
        "n_samples": 6,
    }


def test_the_occupancy_reference_properties_state_no_track() -> None:
    reference = k.reference_track_phenotype(k.Condition.in_vitro)
    properties = CellAdapter._mnase_nucleosome_occupancy_properties(reference)
    assert properties == {
        "graph_level": "global",
        "label_name": "occupancy",
        "label_statistic_name": None,
        "genome_build": k.released_genome_build().model_dump_json(),
        "chromatin_preparations": ["reconstituted"],
        "track_ref": None,
        "n_samples": None,
    }


def test_the_fragment_properties_name_the_replicate_and_leave_its_rows_off() -> None:
    properties = CellAdapter._mnase_mapped_fragment_properties(_replicate())
    assert properties == {
        "graph_level": "global",
        "label_name": "fragments",
        "label_statistic_name": None,
        "genome_build": k.released_genome_build().model_dump_json(),
        "chromatin_preparation": "reconstituted",
        "replicate_id": "InVitro_MS_R1",
        "fragment_ref": _IN_VITRO_REPLICATE.artifact_ref().model_dump_json(),
    }
    assert json.loads(properties["fragment_ref"])["sha256"] == (
        "b32729744beb38d088f710614cc3fa7ad026db0117acacdb4390a834a656baec"
    )


def test_the_fragment_reference_properties_state_no_rows_and_no_replicate() -> None:
    reference = k.reference_fragment_phenotype(_IN_VITRO_REPLICATE)
    properties = CellAdapter._mnase_mapped_fragment_properties(reference)
    assert properties == {
        "graph_level": "global",
        "label_name": "fragments",
        "label_statistic_name": None,
        "genome_build": k.released_genome_build().model_dump_json(),
        "chromatin_preparation": "reconstituted",
        "replicate_id": None,
        "fragment_ref": None,
    }


class _Reference:
    def __init__(self, phenotype: Any) -> None:
        self.phenotype_reference = phenotype


class _Indexed:
    def __init__(self, phenotype: Any) -> None:
        self.reference = _Reference(phenotype)


class _Dataset:
    def __init__(self, phenotypes: list[Any]) -> None:
        self.experiment_reference_index = [_Indexed(p) for p in phenotypes]


class _Experiment:
    def __init__(self, phenotype: Any) -> None:
        self.phenotype = phenotype


def _bare_adapter(dataset: Any) -> CellAdapter:
    adapter = CellAdapter.__new__(CellAdapter)
    adapter.dataset = dataset
    return adapter


def _digest(phenotype: Any) -> str:
    return hashlib.sha256(
        json.dumps(phenotype.model_dump()).encode("utf-8")
    ).hexdigest()


def test_the_occupancy_reference_nodes_are_one_per_distinct_reference() -> None:
    in_vitro = k.reference_track_phenotype(k.Condition.in_vitro)
    ypd = k.reference_track_phenotype(k.Condition.ypd)
    adapter = _bare_adapter(_Dataset([in_vitro, ypd, in_vitro]))
    nodes = adapter._get_mnase_nucleosome_occupancy_phenotype_reference_nodes()
    assert [node.get_label() for node in nodes] == [OCCUPANCY, OCCUPANCY]
    assert [node.get_id() for node in nodes] == [_digest(in_vitro), _digest(ypd)]
    assert [node.get_properties()["chromatin_preparations"] for node in nodes] == [
        ["reconstituted"],
        ["native", "formaldehyde_crosslinked"],
    ]


def test_the_fragment_reference_nodes_are_one_per_distinct_reference() -> None:
    # The two in vitro replicates share one reference (same build, same preparation,
    # no replicate label), a native YPD replicate has another.
    first = k.reference_fragment_phenotype(k.RELEASED_REPLICATES[0])
    second = k.reference_fragment_phenotype(k.RELEASED_REPLICATES[1])
    native = k.reference_fragment_phenotype(
        next(t for t in k.RELEASED_REPLICATES if t.preparation is k._NATIVE)
    )
    adapter = _bare_adapter(_Dataset([first, second, native]))
    nodes = adapter._get_mnase_mapped_fragment_phenotype_reference_nodes()
    assert [node.get_label() for node in nodes] == [FRAGMENT, FRAGMENT]
    assert [node.get_id() for node in nodes] == [_digest(first), _digest(native)]
    assert [node.get_properties()["chromatin_preparation"] for node in nodes] == [
        "reconstituted",
        "native",
    ]


def test_the_occupancy_node_is_content_addressed_by_the_whole_track() -> None:
    phenotype = _track()
    build = CellAdapter._mnase_nucleosome_occupancy_phenotype_node.__wrapped__  # type: ignore[attr-defined]
    node = build(
        _bare_adapter(_Dataset([])),
        {"experiment": _Experiment(phenotype)},
        f"{OCCUPANCY} (chunked)",
    )
    assert node.get_id() == _digest(phenotype)
    assert node.get_label() == OCCUPANCY
    assert node.get_properties()["n_samples"] == 6
    # A different value at one position is a different node.
    other = k.track_phenotype(
        _YPD_TRACK,
        [OccupancyRun(chromosome="1", start=1191, end=1193, values=[0.5, -0.25, 1])],
    )
    assert _digest(other) != _digest(phenotype)


def test_the_fragment_node_is_content_addressed_by_the_whole_table() -> None:
    phenotype = _replicate()
    build = CellAdapter._mnase_mapped_fragment_phenotype_node.__wrapped__  # type: ignore[attr-defined]
    node = build(
        _bare_adapter(_Dataset([])),
        {"experiment": _Experiment(phenotype)},
        f"{FRAGMENT} (chunked)",
    )
    assert node.get_id() == _digest(phenotype)
    assert node.get_label() == FRAGMENT
    assert node.get_properties()["replicate_id"] == "InVitro_MS_R1"
