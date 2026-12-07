# tests/torchcell/adapters/test_weinberg2016_adapter.py
# [[tests.torchcell.adapters.test_weinberg2016_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_weinberg2016_adapter.py
"""``torchcell.adapters.weinberg2016_adapter``: the constructor on a name-only fake dataset, and the
``ribosome footprint phenotype`` node builders it enables on a real schema object.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness``: the dataset's own
phenotype class, no perturbation nodes (every genotype is the unperturbed BY4741) and
no environment perturbation (one medium at one temperature).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest

import torchcell.adapters.weinberg2016_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.weinberg2016_adapter import RibosomeFootprintWeinberg2016Adapter
from torchcell.datamodels.schema import RibosomeFootprintPhenotype
from torchcell.datasets.scerevisiae.weinberg2016 import (
    RibosomeFootprintWeinberg2016Dataset,
)

LABEL = "ribosome footprint phenotype"
CASE = AdapterCase(
    RibosomeFootprintWeinberg2016Adapter,
    "ribosome_footprint_weinberg2016_adapter.yaml",
    Shape(LABEL, perturbation=False),
    RibosomeFootprintWeinberg2016Dataset,
)
PHENOTYPE = RibosomeFootprintPhenotype(
    footprint_rpkm={"YAL001C": 12.34, "YAL034W-A": 0.0}
)
PROPERTIES: dict[str, Any] = {
    "graph_level": "node",
    "label_name": "footprint_rpkm",
    "label_statistic_name": None,
    "footprint_rpkm": '{"YAL001C": 12.34, "YAL034W-A": 0.0}',
    "measurement_type": "ribosome_profiling_rpf_rpkm",
    "replicate_id": None,
}
CONTENT_ID = hashlib.sha256(
    json.dumps(PHENOTYPE.model_dump()).encode("utf-8")
).hexdigest()


def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The conf is exactly the one the dataset's shape needs: 14 node and 12 edge
    methods, the ``ribosome footprint phenotype`` class, no perturbation and no environment perturbation,
    memory_reduction_factor 1.0 on every chunked method.
    """
    assert_construction(CASE, monkeypatch, capsys)


def test_init_refuses_a_missing_conf_before_wandb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(CASE, _init_module, monkeypatch)


class _Experiment:
    phenotype = PHENOTYPE


class _Reference:
    phenotype_reference = PHENOTYPE


class _ReferenceIndex:
    reference = _Reference()


class _Dataset:
    """Two reference-index entries sharing one phenotype reference."""

    experiment_reference_index = [_ReferenceIndex(), _ReferenceIndex()]


def _bare_adapter() -> Any:
    adapter: Any = CellAdapter.__new__(CellAdapter)
    adapter.dataset = _Dataset()
    return adapter


def test_properties_serialize_the_per_gene_dict_and_keep_a_released_zero() -> None:
    """The per-gene dict is one JSON string keyed by the released names, with the
    released 0 still in it; every other field is a typed property.
    """
    assert CellAdapter._ribosome_footprint_properties(PHENOTYPE) == PROPERTIES


def test_experiment_node_is_content_addressed_under_its_own_label() -> None:
    """The chunked handler's undecorated body: the id is the sha256 of the dumped
    phenotype and the node carries the class label the schema yaml declares.
    """
    handler: Any = CellAdapter._ribosome_footprint_phenotype_node
    node = handler.__wrapped__(_bare_adapter(), {"experiment": _Experiment()}, "unused")
    assert node.get_id() == CONTENT_ID
    assert node.get_preferred_id() == f"phenotype_{CONTENT_ID}"
    assert node.get_label() == LABEL
    assert node.get_properties() == {
        **PROPERTIES,
        "id": CONTENT_ID,
        "preferred_id": f"phenotype_{CONTENT_ID}",
    }


def test_reference_collector_emits_one_node_per_distinct_reference() -> None:
    """Two reference-index entries sharing a phenotype reference give ONE node."""
    nodes = _bare_adapter()._get_ribosome_footprint_phenotype_reference_nodes()
    assert [n.get_id() for n in nodes] == [CONTENT_ID]
    assert nodes[0].get_label() == LABEL
    assert nodes[0].get_properties() == {
        **PROPERTIES,
        "id": CONTENT_ID,
        "preferred_id": LABEL,
    }
