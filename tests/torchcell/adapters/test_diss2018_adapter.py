# tests/torchcell/adapters/test_diss2018_adapter.py
# [[tests.torchcell.adapters.test_diss2018_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_diss2018_adapter.py
"""``torchcell.adapters.diss2018_adapter`` constructor tests on a name-only fake dataset.

The adapters add no node or edge builder of their own; what each adds is the conf it
loads (the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected
conf is rebuilt from the dataset's graph shape by ``_adapter_init_harness.expected_conf``:
a protein interaction score phenotype, the two plasmid-borne zippers as first-class
perturbation nodes, and the environment-perturbation lane for the methotrexate and DMSO
of the competition medium.
"""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
from typing import Any, cast

import pytest

import torchcell.adapters.diss2018_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.diss2018_adapter import (
    PpiCisDiss2018Adapter,
    PpiTransDiss2018Adapter,
)
from torchcell.datamodels.schema import ProteinInteractionScorePhenotype, SampleUnit
from torchcell.datasets.scerevisiae.diss2018 import (
    PpiCisDiss2018Dataset,
    PpiTransDiss2018Dataset,
)

_SHAPE = Shape(
    "protein interaction score phenotype", perturbation=True, env_perturbation=True
)
_INIT_CASES = [
    AdapterCase(
        PpiTransDiss2018Adapter,
        "ppi_trans_diss2018_adapter.yaml",
        _SHAPE,
        PpiTransDiss2018Dataset,
    ),
    AdapterCase(
        PpiCisDiss2018Adapter,
        "ppi_cis_diss2018_adapter.yaml",
        _SHAPE,
        PpiCisDiss2018Dataset,
    ),
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf each constructor loads is exactly the one its dataset's shape needs.

    ``PpiTransDiss2018Adapter`` loads ``conf/ppi_trans_diss2018_adapter.yaml`` and
    ``PpiCisDiss2018Adapter`` loads ``conf/ppi_cis_diss2018_adapter.yaml``: the protein
    interaction score phenotype and its reference, perturbation nodes carrying the
    released variant ids, environment perturbation nodes, and
    ``memory_reduction_factor`` 1.0 on every chunked method, checked against the
    dataset ``dataset_adapter_map`` pairs each with.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)


# --------------------------------------------------------------------------- #
# The phenotype node the family adds to ``CellAdapter`` (#1401)
# --------------------------------------------------------------------------- #
def _sha(model: Any) -> str:
    return hashlib.sha256(json.dumps(model.model_dump()).encode("utf-8")).hexdigest()


def _phenotype(**overrides: Any) -> ProteinInteractionScorePhenotype:
    fields: dict[str, Any] = {
        "interaction_score": 0.41,
        "measurement_type": "deeppca_dhfr_pca_ppi_score",
        "score_units": "relative enrichment, wild type = 1",
        "interactor_a": "Fos",
        "interactor_b": "Jun",
        "input_count": 11,
        "output_count": 1,
        "count_unit": "unique UMIs",
        "library_id": "trans",
        "replicate_id": "2",
    }
    fields.update(overrides)
    return ProteinInteractionScorePhenotype(**fields)


def test_the_phenotype_node_projects_every_field_as_a_scalar() -> None:
    """One variant per record per replicate: the score, both counts and the replicate."""
    phenotype = _phenotype()
    method = cast(Any, CellAdapter._protein_interaction_score_phenotype_node)
    node = method.__wrapped__(
        CellAdapter.__new__(CellAdapter),
        {"experiment": SimpleNamespace(phenotype=phenotype)},
        "protein interaction score phenotype (chunked)",
    )
    pid = _sha(phenotype)
    assert (node.get_id(), node.get_label(), node.get_preferred_id()) == (
        pid,
        "protein interaction score phenotype",
        f"phenotype_{pid}",
    )
    assert node.get_properties() == {
        "graph_level": "edge",
        "label_name": "interaction_score",
        "label_statistic_name": None,
        "interaction_score": 0.41,
        "measurement_type": "deeppca_dhfr_pca_ppi_score",
        "score_units": "relative enrichment, wild type = 1",
        "interactor_a": "Fos",
        "interactor_b": "Jun",
        "input_count": 11,
        "output_count": 1,
        "count_unit": "unique UMIs",
        "library_id": "trans",
        "n_samples": None,
        "sample_unit": None,
        "replicate_id": "2",
        "id": pid,
        "preferred_id": f"phenotype_{pid}",
    }


def test_an_aggregate_phenotype_projects_its_sample_unit_by_value() -> None:
    """An aggregate states n and its unit; the enum is served as its string value."""
    aggregate = _phenotype(
        replicate_id=None,
        n_samples=3,
        sample_unit=SampleUnit.biological_replicate,
        input_count=None,
        output_count=None,
        count_unit=None,
    )
    props = CellAdapter._protein_interaction_score_properties(aggregate)
    assert (props["n_samples"], props["sample_unit"], props["replicate_id"]) == (
        3,
        "biological_replicate",
        None,
    )
    assert (props["input_count"], props["output_count"], props["count_unit"]) == (
        None,
        None,
        None,
    )


def test_the_reference_nodes_are_one_per_distinct_reference_phenotype() -> None:
    """Three replicates give three wild-type references; a repeated one is served once."""
    references = [
        _phenotype(
            interaction_score=1.0,
            input_count=None,
            output_count=None,
            count_unit=None,
            replicate_id=k,
        )
        for k in ("1", "2", "3", "1")
    ]
    adapter = CellAdapter.__new__(CellAdapter)
    adapter.dataset = cast(
        Any,
        SimpleNamespace(
            experiment_reference_index=[
                SimpleNamespace(reference=SimpleNamespace(phenotype_reference=p))
                for p in references
            ]
        ),
    )
    nodes = adapter._get_protein_interaction_score_phenotype_reference_nodes()
    assert [n.get_id() for n in nodes] == [_sha(p) for p in references[:3]]
    assert {n.get_label() for n in nodes} == {"protein interaction score phenotype"}
    assert {n.get_preferred_id() for n in nodes} == {
        "protein interaction score phenotype"
    }
    assert [n.get_properties()["replicate_id"] for n in nodes] == ["1", "2", "3"]
    assert {n.get_properties()["interaction_score"] for n in nodes} == {1.0}
