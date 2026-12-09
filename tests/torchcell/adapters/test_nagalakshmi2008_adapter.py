# tests/torchcell/adapters/test_nagalakshmi2008_adapter.py
# [[tests.torchcell.adapters.test_nagalakshmi2008_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_nagalakshmi2008_adapter.py
"""``torchcell.adapters.nagalakshmi2008_adapter``: the conf it loads and the node
class it enables.

The adapter class adds no builder of its own; what it adds is the conf it loads (the
knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness``: the dataset's own
phenotype class, no perturbation nodes (the one genotype is the unperturbed BY4741)
and no environment perturbation (one medium at one temperature). The ``rnaseq log
expression phenotype`` node class is new with this dataset, so its properties are
pinned here on a hand-built phenotype.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest

import torchcell.adapters.nagalakshmi2008_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.nagalakshmi2008_adapter import (
    RnaSeqLogExpressionNagalakshmi2008Adapter,
)
from torchcell.datasets.scerevisiae import nagalakshmi2008 as n

EXPRESSION_LABEL = "rnaseq log expression phenotype"
CASE = AdapterCase(
    RnaSeqLogExpressionNagalakshmi2008Adapter,
    "rnaseq_log_expression_nagalakshmi2008_adapter.yaml",
    Shape(EXPRESSION_LABEL, perturbation=False),
    n.RnaSeqLogExpressionNagalakshmi2008Dataset,
)


def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The conf is exactly the one the dataset's shape needs: 14 node and 12 edge
    methods, the dataset's own phenotype class, no perturbation and no environment
    perturbation, memory_reduction_factor 1.0 on every chunked method.
    """
    assert_construction(CASE, monkeypatch, capsys)


def test_init_refuses_a_missing_conf_before_wandb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(CASE, _init_module, monkeypatch)


def _content_id(phenotype: Any) -> str:
    return hashlib.sha256(
        json.dumps(phenotype.model_dump()).encode("utf-8")
    ).hexdigest()


class _Experiment:
    def __init__(self, phenotype: Any) -> None:
        self.phenotype = phenotype


class _Reference:
    def __init__(self, phenotype: Any) -> None:
        self.phenotype_reference = phenotype


class _Indexed:
    def __init__(self, phenotype: Any) -> None:
        self.reference = _Reference(phenotype)


class _Dataset:
    def __init__(self, phenotypes: list[Any]) -> None:
        self.experiment_reference_index = [_Indexed(p) for p in phenotypes]


def _bare_adapter(phenotypes: list[Any]) -> Any:
    adapter: Any = CellAdapter.__new__(CellAdapter)
    adapter.dataset = _Dataset(phenotypes)
    return adapter


# --------------------------------------------------------------------------- #
# rnaseq log expression phenotype
# --------------------------------------------------------------------------- #
LEVELS = n.expression_phenotype({"YAL001C": 4.25, "YAL002W": -1.0, "YAL003W": 0.0})
LEVEL_PROPERTIES: dict[str, Any] = {
    "graph_level": "node",
    "label_name": "expression_log2",
    "label_statistic_name": None,
    "expression_log2": '{"YAL001C": 4.25, "YAL002W": -1.0, "YAL003W": 0.0}',
    "measurement_type": "rnaseq_poly_a_median_tag_count_last_30bp_of_orf_log2",
    "replicate_id": None,
}


def test_expression_properties_serialize_the_levels_as_released() -> None:
    """The per-gene dict is one JSON string keyed by the released names, a negative
    level and a released 0 still in it; every other field is a typed property.
    """
    assert CellAdapter._rnaseq_log_expression_properties(LEVELS) == LEVEL_PROPERTIES


def test_expression_node_is_content_addressed_under_its_own_label() -> None:
    """The chunked handler's undecorated body: the id is the sha256 of the dumped
    phenotype and the node carries the class label the schema yaml declares.
    """
    handler: Any = CellAdapter._rnaseq_log_expression_phenotype_node
    node = handler.__wrapped__(
        _bare_adapter([]), {"experiment": _Experiment(LEVELS)}, "unused"
    )
    content_id = _content_id(LEVELS)
    assert node.get_id() == content_id
    assert node.get_label() == EXPRESSION_LABEL
    assert node.get_properties() == {
        **LEVEL_PROPERTIES,
        "id": content_id,
        "preferred_id": f"phenotype_{content_id}",
    }


def test_expression_reference_collector_emits_one_node_per_distinct_reference() -> None:
    """Two reference-index entries sharing a phenotype reference give ONE node."""
    adapter = _bare_adapter([LEVELS, LEVELS])
    nodes = adapter._get_rnaseq_log_expression_phenotype_reference_nodes()
    content_id = _content_id(LEVELS)
    assert [node.get_id() for node in nodes] == [content_id]
    assert nodes[0].get_label() == EXPRESSION_LABEL
    assert nodes[0].get_properties() == {
        **LEVEL_PROPERTIES,
        "id": content_id,
        "preferred_id": EXPRESSION_LABEL,
    }
