# tests/torchcell/adapters/test_brogaard2012_adapter.py
# [[tests.torchcell.adapters.test_brogaard2012_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_brogaard2012_adapter.py
"""``torchcell.adapters.brogaard2012_adapter``: the conf it loads and the node it adds.

The adapter class adds no builder of its own; what it adds is the conf it loads (the
knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness.expected_conf``: a
nucleosome-position phenotype, perturbation nodes (the two edited histone H4 genes) and
no environment perturbation (one medium). The ``nucleosome position phenotype`` node
class is new with this dataset, so its properties are pinned here on a hand-built map
and on the reference's typed gap.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest

import torchcell.adapters.brogaard2012_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.brogaard2012_adapter import (
    NucleosomePositionBrogaard2012Adapter,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datamodels.schema import (
    NucleosomeCall,
    NucleosomeMapKind,
    NucleosomePositionPhenotype,
)
from torchcell.datasets.scerevisiae import brogaard2012 as b
from torchcell.datasets.scerevisiae.brogaard2012 import (
    NucleosomePositionBrogaard2012Dataset,
)

_INIT_CASES = [
    AdapterCase(
        NucleosomePositionBrogaard2012Adapter,
        "nucleosome_position_brogaard2012_adapter.yaml",
        Shape("nucleosome position phenotype"),
        NucleosomePositionBrogaard2012Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    ``conf/nucleosome_position_brogaard2012_adapter.yaml``: 15 node and 13 edge methods
    (``nucleosome position phenotype``; gene-keyed genotype with perturbation nodes; no
    environment perturbation; memory_reduction_factor 1.0 on every chunked method),
    checked against the dataset ``dataset_adapter_map`` pairs it with.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)


def _map() -> NucleosomePositionPhenotype:
    return b.map_phenotype(
        b.UNIQUE_MAP,
        [
            NucleosomeCall(
                chromosome="chrI", start=72, ncp_score=1.06, ncp_score_noise_ratio=0.599
            ),
            NucleosomeCall(
                chromosome="chrII",
                start=371,
                ncp_score=4.26,
                ncp_score_noise_ratio=1.331,
            ),
        ],
    )


def test_the_phenotype_properties_carry_the_calls_as_rows_in_release_order() -> None:
    properties = CellAdapter._nucleosome_position_properties(_map())
    assert properties == {
        "graph_level": "global",
        "label_name": "nucleosomes",
        "label_statistic_name": None,
        "map_kind": "unique",
        "genome_build": b.released_genome_build().model_dump_json(),
        "nucleosomes": '[["chrI", 72, 1.06, 0.599], ["chrII", 371, 4.26, 1.331]]',
        "call_ref": '{"tier":"raw","key":"brogaardMapNucleosomePositions2012",'
        '"path":"si/si5.txt","member":null,"sha256":'
        '"8e2b583c32a1b34a1f736286d00ae3f5ea345da576cf56a295c2b0d5144af4d8",'
        '"bytes":2701720,"media_type":"text/plain"}',
        "n_samples": 6,
    }


def test_the_reference_properties_state_no_calls() -> None:
    reference = b.reference_phenotype(NucleosomeMapKind.redundant)
    properties = CellAdapter._nucleosome_position_properties(reference)
    assert properties == {
        "graph_level": "global",
        "label_name": "nucleosomes",
        "label_statistic_name": None,
        "map_kind": "redundant",
        "genome_build": b.released_genome_build().model_dump_json(),
        "nucleosomes": None,
        "call_ref": None,
        "n_samples": None,
    }


class _Reference:
    def __init__(self, phenotype: NucleosomePositionPhenotype) -> None:
        self.phenotype_reference = phenotype


class _Indexed:
    def __init__(self, phenotype: NucleosomePositionPhenotype) -> None:
        self.reference = _Reference(phenotype)


class _Dataset:
    def __init__(self, phenotypes: list[NucleosomePositionPhenotype]) -> None:
        self.experiment_reference_index = [_Indexed(p) for p in phenotypes]


def _bare_adapter(dataset: Any) -> CellAdapter:
    adapter = CellAdapter.__new__(CellAdapter)
    adapter.dataset = dataset
    return adapter


def test_the_reference_nodes_are_one_per_distinct_reference_map() -> None:
    unique = b.reference_phenotype(NucleosomeMapKind.unique)
    redundant = b.reference_phenotype(NucleosomeMapKind.redundant)
    adapter = _bare_adapter(_Dataset([unique, redundant, unique]))
    nodes = adapter._get_nucleosome_position_phenotype_reference_nodes()
    assert [node.get_label() for node in nodes] == [
        "nucleosome position phenotype",
        "nucleosome position phenotype",
    ]
    assert [node.get_id() for node in nodes] == [
        hashlib.sha256(json.dumps(p.model_dump()).encode("utf-8")).hexdigest()
        for p in (unique, redundant)
    ]
    assert [node.get_properties()["map_kind"] for node in nodes] == [
        "unique",
        "redundant",
    ]


class _Experiment:
    def __init__(self, phenotype: NucleosomePositionPhenotype) -> None:
        self.phenotype = phenotype


def test_the_experiment_node_is_content_addressed_by_the_whole_map() -> None:
    phenotype = _map()
    build = CellAdapter._nucleosome_position_phenotype_node.__wrapped__  # type: ignore[attr-defined]
    node = build(
        _bare_adapter(_Dataset([])),
        {"experiment": _Experiment(phenotype)},
        "nucleosome position phenotype (chunked)",
    )
    digest = hashlib.sha256(
        json.dumps(phenotype.model_dump()).encode("utf-8")
    ).hexdigest()
    assert node.get_id() == digest
    assert node.get_label() == "nucleosome position phenotype"
    assert node.get_properties()["map_kind"] == "unique"
