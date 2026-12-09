# tests/torchcell/adapters/test_causton2001_adapter.py
# [[tests.torchcell.adapters.test_causton2001_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_causton2001_adapter.py
"""``torchcell.adapters.causton2001_adapter`` constructor and phenotype-node tests.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness.expected_conf``: a
single channel microarray expression phenotype, perturbation nodes (the released
deletions and the integrated ``HSP82`` copy of the two W303 strains), and the
environment-perturbation lane, since the added agent and the resulting pH of a
culture are environment perturbations. The node methods the conf enables are new with
this dataset (#1608), so they are tested here on the loader's own phenotypes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import yaml

import torchcell
import torchcell.adapters.causton2001_adapter as _init_module
import torchcell.datasets.scerevisiae.causton2001 as causton
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.causton2001_adapter import (
    SingleChannelMicroarrayCauston2001Adapter,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datamodels import schema as s
from torchcell.datasets.scerevisiae.causton2001 import (
    SingleChannelMicroarrayCauston2001Dataset,
)
from torchcell.knowledge_graphs.kg_manifest import SCHEMA_CONFIG_RELPATH

REPO_ROOT = Path(torchcell.__file__).resolve().parent.parent
LABEL = "single channel microarray expression phenotype"

_INIT_CASES = [
    AdapterCase(
        SingleChannelMicroarrayCauston2001Adapter,
        "single_channel_microarray_causton2001_adapter.yaml",
        Shape(LABEL, perturbation=True, env_perturbation=True),
        SingleChannelMicroarrayCauston2001Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    ``SingleChannelMicroarrayCauston2001Adapter`` loads
    ``conf/single_channel_microarray_causton2001_adapter.yaml``: the single channel
    microarray expression phenotype and its reference, perturbation nodes, the
    environment perturbation and its reference, and ``memory_reduction_factor`` 1.0
    on every chunked method, checked against the dataset ``dataset_adapter_map``
    pairs it with.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)


# --------------------------------------------------------------------------- #
# the phenotype node the conf enables (#1608)
# --------------------------------------------------------------------------- #
PRESENT = s.MicroarrayDetectionCall.present
ABSENT = s.MicroarrayDetectionCall.absent
HEAT_ZERO = ("Heat 0' (A)", "Heat 0' (B)")


def _table() -> causton.ReleasedTable:
    """Two ORFs on the two heat time-0 arrays and one later array."""
    columns = [*HEAT_ZERO, "Heat 15'"]
    signals = ((120.5, 20.0), (130.5, 40.0), (300.0, 20.0))
    calls = ((PRESENT, ABSENT), (PRESENT, PRESENT), (PRESENT, ABSENT))
    orfs = ["YBR001C", "YAL001C"]
    return causton.ReleasedTable(
        orfs=orfs,
        genes=["NTH2", "TFC3"],
        columns=columns,
        values={c: dict(zip(orfs, v, strict=True)) for c, v in zip(columns, signals)},
        calls={c: dict(zip(orfs, v, strict=True)) for c, v in zip(columns, calls)},
    )


def _sample() -> s.SingleChannelMicroarrayExpressionPhenotype:
    return causton.sample_phenotype(_table(), "Heat 15'", "Affymetrix YE6100")


def _reference() -> s.SingleChannelMicroarrayExpressionPhenotype:
    return causton.reference_phenotype(_table(), causton.SERIES["Heat"])


def _phenotype_id(phenotype: s.SingleChannelMicroarrayExpressionPhenotype) -> str:
    return hashlib.sha256(
        json.dumps(phenotype.model_dump()).encode("utf-8")
    ).hexdigest()


def test_the_phenotype_node_projects_signal_and_call_as_sorted_json() -> None:
    """The node's properties are the graph class's, in its order; dicts as JSON."""
    phenotype = _sample()
    adapter = CellAdapter.__new__(CellAdapter)
    handler = cast(
        Any, CellAdapter._single_channel_microarray_expression_phenotype_node
    ).__wrapped__
    node = handler(
        adapter,
        {"experiment": SimpleNamespace(phenotype=phenotype)},
        f"{LABEL} (chunked)",
    )
    pid = _phenotype_id(phenotype)
    assert (node.get_id(), node.get_label(), node.get_preferred_id()) == (
        pid,
        LABEL,
        f"phenotype_{pid}",
    )
    props = {
        k: v
        for k, v in node.get_properties().items()
        if k not in {"id", "preferred_id"}
    }
    assert props == {
        "graph_level": "node",
        "label_name": "expression_intensity",
        "label_statistic_name": None,
        "expression_intensity": '{"YAL001C": 20.0, "YBR001C": 300.0}',
        "detection_call": '{"YAL001C": "absent", "YBR001C": "present"}',
        "measurement_type": causton.MEASUREMENT_TYPE,
        "array_platform": "Affymetrix YE6100",
        "intensity_floor": 20.0,
        "replicate_id": "Heat 15'",
    }
    schema = yaml.safe_load((REPO_ROOT / SCHEMA_CONFIG_RELPATH).read_text("utf-8"))
    assert list(props) == list(schema[LABEL]["properties"])


def test_a_two_array_reference_projects_its_gapped_call_and_label_as_none() -> None:
    """The mean of two time-0 arrays has no call and no array label of its own."""
    props = CellAdapter._single_channel_microarray_expression_properties(_reference())
    assert props["expression_intensity"] == '{"YAL001C": 30.0, "YBR001C": 125.5}'
    assert (props["detection_call"], props["replicate_id"]) == (None, None)
    assert props["intensity_floor"] == 20.0


def test_the_reference_nodes_are_one_per_distinct_reference_phenotype() -> None:
    """A reference repeated across records is one node, under the class's label."""
    reference = _reference()
    sample = _sample()
    adapter = CellAdapter.__new__(CellAdapter)
    adapter.dataset = SimpleNamespace(
        experiment_reference_index=[
            SimpleNamespace(reference=SimpleNamespace(phenotype_reference=p))
            for p in (reference, reference, sample)
        ]
    )
    nodes = (
        adapter._get_single_channel_microarray_expression_phenotype_reference_nodes()
    )
    assert [n.get_id() for n in nodes] == [
        _phenotype_id(reference),
        _phenotype_id(sample),
    ]
    assert {(n.get_label(), n.get_preferred_id()) for n in nodes} == {(LABEL, LABEL)}
    assert nodes[0].get_properties()["detection_call"] is None
