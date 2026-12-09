# tests/torchcell/adapters/test_brettner2024_adapter.py
# [[tests.torchcell.adapters.test_brettner2024_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_brettner2024_adapter.py
"""``torchcell.adapters.brettner2024_adapter``: the conf it loads and the node its
phenotype projects to.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness.expected_conf``: a
``splitseq expression phenotype``, the perturbation methods every plain-genotype conf
enables (they write nothing for an unperturbed genotype), and no
environment-perturbation method (no culture holds an added compound). The node tests
pin the ``splitseq expression phenotype`` projection: dicts and per-combination lists
as JSON strings, a pool's unlisted members as absent properties, scalars typed, the id
the sha256 of the phenotype dump, and the emitted property set exactly the schema
config's declared set.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import yaml

import torchcell.adapters.brettner2024_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.brettner2024_adapter import (
    GrowthCurveSplitSeqBrettner2024Adapter,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datamodels.schema import SplitSeqExpressionPhenotype
from torchcell.datasets.scerevisiae.brettner2024 import (
    GrowthCurveSplitSeqBrettner2024Dataset,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
SCHEMA = yaml.safe_load(
    (REPO_ROOT / "biocypher" / "config" / "torchcell_schema_config.yaml").read_text(
        encoding="utf-8"
    )
)
NODE = "splitseq expression phenotype"
BARCODE = "AAAAAAAA_CCCCCCCC_GGGGGGGG"
OTHER_BARCODE = "AAAAAAAA_CCCCCCCC_TTTTTTTT"
LISTS = (
    "barcodes",
    "barcode_libraries",
    "barcode_total_umis",
    "round1_primer_wells",
    "round1_primer_types",
    "rt_wells",
)

_INIT_CASES = [
    AdapterCase(
        GrowthCurveSplitSeqBrettner2024Adapter,
        "growth_curve_split_seq_brettner2024_adapter.yaml",
        Shape(NODE, perturbation=True, env_perturbation=False),
        GrowthCurveSplitSeqBrettner2024Dataset,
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


def _combination(**overrides: Any) -> SplitSeqExpressionPhenotype:
    """One barcode combination: a multi-mapped half UMI on each of two rRNA copies."""
    fields: dict[str, Any] = {
        "splitseq_umi_count": {"YGR192C": 2.0, "RDN25-1": 0.5, "RDN25-2": 0.5},
        "total_umis": 3.0,
        "n_features": 5,
        "feature_universe_sha256": "f" * 64,
        "n_barcodes": 1,
        "library_barcode_counts": {"exp3s1": 1},
        "barcodes": [BARCODE],
        "barcode_libraries": ["exp3s1"],
        "barcode_total_umis": [3.0],
        "round1_primer_wells": ["E1"],
        "round1_primer_types": ["random hexamer"],
        "rt_wells": ["A1"],
    }
    fields.update(overrides)
    return SplitSeqExpressionPhenotype(**fields)


def _pool(**overrides: Any) -> SplitSeqExpressionPhenotype:
    """Two combinations summed, their members unlisted (the leaf's rule for a pool)."""
    fields: dict[str, Any] = {
        "splitseq_umi_count": {"YGR192C": 5.0, "RDN25-1": 0.5},
        "total_umis": 5.5,
        "n_barcodes": 2,
        "library_barcode_counts": {"exp3s1": 1, "exp3s2": 1},
        **dict.fromkeys(LISTS),
    }
    fields.update(overrides)
    return _combination(**fields)


def _sha(model: Any) -> str:
    return hashlib.sha256(json.dumps(model.model_dump()).encode("utf-8")).hexdigest()


def test_the_node_projects_dicts_and_lists_as_json_and_keeps_scalars_typed() -> None:
    phenotype = _combination()
    method = cast(Any, CellAdapter._splitseq_expression_phenotype_node).__wrapped__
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
        "label_name": "splitseq_umi_count",
        "label_statistic_name": None,
        "splitseq_umi_count": '{"RDN25-1": 0.5, "RDN25-2": 0.5, "YGR192C": 2.0}',
        "total_umis": 3.0,
        "n_features": 5,
        "feature_universe_sha256": "f" * 64,
        "n_barcodes": 1,
        "library_barcode_counts": '{"exp3s1": 1}',
        "barcodes": f'["{BARCODE}"]',
        "barcode_libraries": '["exp3s1"]',
        "barcode_total_umis": "[3.0]",
        "round1_primer_wells": '["E1"]',
        "round1_primer_types": '["random hexamer"]',
        "rt_wells": '["A1"]',
        "measurement_type": "splitseq_umi_count",
    }
    declared = set(SCHEMA[NODE]["properties"])
    assert set(node.get_properties()) - {"id", "preferred_id"} == declared
    assert declared == set(SplitSeqExpressionPhenotype.model_fields) - {
        "provenance_gaps"
    }
    assert SCHEMA[NODE]["properties"]["total_umis"] == "float"
    assert SCHEMA[NODE]["is_a"] == "phenotypic feature"
    assert NODE in SCHEMA["phenotype member of"]["source"]


def test_a_pool_that_lists_no_member_has_no_list_property_value() -> None:
    """``None`` stays ``None``: the string ``"null"`` would read as a listed value."""
    properties = CellAdapter._splitseq_expression_properties(_pool())
    assert {name: properties[name] for name in LISTS} == dict.fromkeys(LISTS)
    assert properties["n_barcodes"] == 2
    assert properties["library_barcode_counts"] == '{"exp3s1": 1, "exp3s2": 1}'
    assert properties["splitseq_umi_count"] == '{"RDN25-1": 0.5, "YGR192C": 5.0}'
    assert CellAdapter._json_or_none(None) is None
    assert CellAdapter._json_or_none([]) == "[]"


def test_the_reference_collector_emits_each_distinct_phenotype_once() -> None:
    a = _pool()
    b = _pool(library_barcode_counts={"exp3s1": 2})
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
    nodes = adapter._get_splitseq_expression_phenotype_reference_nodes()
    assert [n.get_id() for n in nodes] == [_sha(a), _sha(b)]
    assert {n.get_preferred_id() for n in nodes} == {NODE}
    assert {n.get_label() for n in nodes} == {NODE}
    assert nodes[1].get_properties()["library_barcode_counts"] == '{"exp3s1": 2}'
    assert nodes[0].get_properties()["barcodes"] is None
