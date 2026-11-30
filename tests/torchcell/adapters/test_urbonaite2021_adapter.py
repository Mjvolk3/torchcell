# tests/torchcell/adapters/test_urbonaite2021_adapter.py
# [[tests.torchcell.adapters.test_urbonaite2021_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_urbonaite2021_adapter.py
"""``torchcell.adapters.urbonaite2021_adapter``: the conf it loads and the node its
phenotype projects to.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness.expected_conf``: a
``dropseq expression phenotype``, the perturbation methods every plain-genotype conf
enables (they write nothing for an unperturbed genotype), and environment-perturbation
nodes for DMSO, mycophenolic acid and guanine. The node tests pin the
``dropseq expression phenotype`` projection: dicts and per-cell lists as JSON strings,
scalars typed, the id the sha256 of the phenotype dump, and the emitted property set
exactly the schema config's declared set.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import yaml

import torchcell.adapters.urbonaite2021_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.urbonaite2021_adapter import (
    DrugTreatmentDropSeqUrbonaite2021Adapter,
)
from torchcell.datamodels.schema import DropSeqExpressionPhenotype
from torchcell.datasets.scerevisiae.urbonaite2021 import (
    DrugTreatmentDropSeqUrbonaite2021Dataset,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
SCHEMA = yaml.safe_load(
    (REPO_ROOT / "biocypher" / "config" / "torchcell_schema_config.yaml").read_text(
        encoding="utf-8"
    )
)
NODE = "dropseq expression phenotype"

_INIT_CASES = [
    AdapterCase(
        DrugTreatmentDropSeqUrbonaite2021Adapter,
        "drug_treatment_dropseq_urbonaite2021_adapter.yaml",
        Shape(NODE, perturbation=True, env_perturbation=True),
        DrugTreatmentDropSeqUrbonaite2021Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs."""
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)


def _phenotype(**overrides: Any) -> DropSeqExpressionPhenotype:
    fields: dict[str, Any] = {
        "dropseq_umi_count": {"YGR192C": 5, "LSR1": 2},
        "total_umis": 7,
        "n_features": 3,
        "feature_universe_sha256": "f" * 64,
        "n_cells": 2,
        "library_cell_counts": {"DMSO": 2},
        "cell_barcodes": ["GGGT", "AAAC"],
        "cell_libraries": ["DMSO", "DMSO"],
        "cell_total_umis": [5, 2],
    }
    fields.update(overrides)
    return DropSeqExpressionPhenotype(**fields)


def _sha(model: Any) -> str:
    return hashlib.sha256(json.dumps(model.model_dump()).encode("utf-8")).hexdigest()


def test_the_node_projects_dicts_and_lists_as_json_and_keeps_scalars_typed() -> None:
    phenotype = _phenotype()
    method = cast(Any, CellAdapter._dropseq_expression_phenotype_node).__wrapped__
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
        "label_name": "dropseq_umi_count",
        "label_statistic_name": None,
        "dropseq_umi_count": '{"LSR1": 2, "YGR192C": 5}',
        "total_umis": 7,
        "n_features": 3,
        "feature_universe_sha256": "f" * 64,
        "n_cells": 2,
        "library_cell_counts": '{"DMSO": 2}',
        "cell_barcodes": '["GGGT", "AAAC"]',
        "cell_libraries": '["DMSO", "DMSO"]',
        "cell_total_umis": "[5, 2]",
        "measurement_type": "dropseq_umi_count",
    }
    declared = set(SCHEMA[NODE]["properties"])
    assert set(node.get_properties()) - {"id", "preferred_id"} == declared
    assert declared == set(DropSeqExpressionPhenotype.model_fields) - {
        "provenance_gaps"
    }
    assert SCHEMA[NODE]["is_a"] == "phenotypic feature"
    assert NODE in SCHEMA["phenotype member of"]["source"]


def test_the_reference_collector_emits_each_distinct_phenotype_once() -> None:
    a = _phenotype()
    b = _phenotype(cell_barcodes=["AAAC", "GGGT"], cell_total_umis=[2, 5])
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
    nodes = adapter._get_dropseq_expression_phenotype_reference_nodes()
    assert [n.get_id() for n in nodes] == [_sha(a), _sha(b)]
    assert {n.get_preferred_id() for n in nodes} == {NODE}
    assert nodes[1].get_properties()["cell_barcodes"] == '["AAAC", "GGGT"]'
