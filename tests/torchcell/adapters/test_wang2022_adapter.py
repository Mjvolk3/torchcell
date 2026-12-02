# tests/torchcell/adapters/test_wang2022_adapter.py
# [[tests.torchcell.adapters.test_wang2022_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_wang2022_adapter.py
"""``torchcell.adapters.wang2022_adapter`` and the ``single cell read count phenotype``
node it serves.

The adapter adds the conf it loads (the knowledge-graph enable-list) and the
``CellAdapter`` wiring; the expected conf is rebuilt from the dataset's graph shape by
``_adapter_init_harness.expected_conf``: a single-cell read-count phenotype, no
perturbation node (every record is the wild type) and no environment perturbation.

The node class is new with Wang 2022, so its projection is pinned here too: the two
per-gene dicts are JSON strings, a gapped field is the JSON ``null``, the totals, the
cell count and the cell label stay typed, the node id is the sha256 of the phenotype
dump, the reference collector emits one node per distinct reference phenotype, and the
emitted property set is exactly the schema config's declared set.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import yaml

import torchcell.adapters.wang2022_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.wang2022_adapter import AgingSingleCellWang2022Adapter
from torchcell.datamodels.schema import SingleCellReadCountPhenotype
from torchcell.datasets.scerevisiae.wang2022 import AgingSingleCellWang2022Dataset
from torchcell.verification.sourced import ProvenanceGap, ProvenanceGapReason

REPO_ROOT = Path(__file__).resolve().parents[3]
SCHEMA = yaml.safe_load(
    (REPO_ROOT / "biocypher" / "config" / "torchcell_schema_config.yaml").read_text(
        encoding="utf-8"
    )
)
NODE = "single cell read count phenotype"

_INIT_CASES = [
    AdapterCase(
        AgingSingleCellWang2022Adapter,
        "aging_single_cell_wang2022_adapter.yaml",
        Shape(NODE, perturbation=False),
        AgingSingleCellWang2022Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    ``AgingSingleCellWang2022Adapter`` loads
    ``conf/aging_single_cell_wang2022_adapter.yaml`` (``single cell read count
    phenotype``; a plain genotype node with no perturbation pair; no environment
    perturbations; memory_reduction_factor 1.0 on every chunked method), checked against
    the dataset ``dataset_adapter_map`` pairs it with.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)


def _cell(**overrides: Any) -> SingleCellReadCountPhenotype:
    fields: dict[str, Any] = {
        "read_count": {"YAL002W": 5, "YAL001C": 0},
        "log2_normalized_count": {"YAL002W": 2.5},
        "n_cells": 1,
        "total_reads": 9,
        "spike_in_reads": 4,
        "n_genes_detected": 1,
        "replicate_id": "A1",
    }
    fields.update(overrides)
    return SingleCellReadCountPhenotype(**fields)


def _group() -> SingleCellReadCountPhenotype:
    return _cell(
        read_count={"YAL002W": 7, "YAL001C": 3},
        log2_normalized_count=None,
        n_cells=2,
        total_reads=20,
        n_genes_detected=None,
        replicate_id=None,
        provenance_gaps=[
            ProvenanceGap(
                field=field, reason=ProvenanceGapReason.not_released_by_primary
            )
            for field in ("log2_normalized_count", "n_genes_detected")
        ],
    )


def _sha(model: Any) -> str:
    return hashlib.sha256(json.dumps(model.model_dump()).encode("utf-8")).hexdigest()


def test_the_node_projects_dicts_as_json_and_keeps_scalars_typed() -> None:
    phenotype = _cell()
    method = cast(Any, CellAdapter._single_cell_read_count_phenotype_node).__wrapped__
    node = method(
        CellAdapter.__new__(CellAdapter),
        {"experiment": SimpleNamespace(phenotype=phenotype)},
        f"{NODE} (chunked)",
    )
    pid = _sha(phenotype)
    assert (node.get_id(), node.get_label(), node.get_preferred_id()) == (
        pid,
        NODE,
        f"phenotype_{pid}",
    )
    assert node.get_properties() == {
        "id": pid,
        "preferred_id": f"phenotype_{pid}",
        "graph_level": "node",
        "label_name": "read_count",
        "label_statistic_name": None,
        "read_count": json.dumps(phenotype.read_count),
        "log2_normalized_count": '{"YAL002W": 2.5}',
        "n_cells": 1,
        "total_reads": 9,
        "spike_in_reads": 4,
        "n_genes_detected": 1,
        "replicate_id": "A1",
        "measurement_type": "scrnaseq_read_count",
    }
    # a released zero is a key of the projected dict, not an absent feature
    assert json.loads(node.get_properties()["read_count"]) == {
        "YAL001C": 0,
        "YAL002W": 5,
    }
    declared = set(SCHEMA[NODE]["properties"])
    assert set(node.get_properties()) - {"id", "preferred_id"} == declared
    assert declared == set(SingleCellReadCountPhenotype.model_fields) - {
        "provenance_gaps"
    }
    assert NODE in SCHEMA["phenotype member of"]["source"]


def test_a_group_sum_projects_its_gapped_fields_as_null() -> None:
    props = CellAdapter._single_cell_read_count_properties(_group())
    assert props["log2_normalized_count"] == "null"
    assert (props["n_genes_detected"], props["replicate_id"]) == (None, None)
    assert (props["n_cells"], props["total_reads"]) == (2, 20)


def test_two_cells_of_one_condition_are_two_nodes() -> None:
    assert _sha(_cell()) != _sha(_cell(replicate_id="A2"))


def test_the_reference_collector_emits_each_distinct_phenotype_once() -> None:
    a = _group()
    b = _cell(replicate_id=None)
    adapter = CellAdapter.__new__(CellAdapter)
    adapter.dataset = cast(
        Any,
        SimpleNamespace(
            experiment_reference_index=[
                SimpleNamespace(reference=SimpleNamespace(phenotype_reference=p))
                for p in (a, b, a)
            ]
        ),
    )
    nodes = adapter._get_single_cell_read_count_phenotype_reference_nodes()
    assert [n.get_id() for n in nodes] == [_sha(a), _sha(b)]
    assert {n.get_preferred_id() for n in nodes} == {NODE}
    assert {n.get_label() for n in nodes} == {NODE}
    assert nodes[0].get_properties()["n_cells"] == 2
