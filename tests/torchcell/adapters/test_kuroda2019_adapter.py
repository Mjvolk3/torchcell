# tests/torchcell/adapters/test_kuroda2019_adapter.py
"""The Kuroda 2019 tolerance-factor adapter conf enables only methods the CellAdapter
has, and a real scratch build of the loader projects onto the strain-resolved nodes.

Isobutanol and ethanol are compound nodes, which is what lets the screen join the other
datasets that add the same alcohols, so their InChIKeys and doses have to reach the
graph; a released name that is not a systematic name has to reach it as released.
"""

from __future__ import annotations

import gc
import json
import os.path as osp
from pathlib import Path
from typing import Any

import pytest

import torchcell.adapters.cell_adapter as cell_adapter_module
import torchcell.adapters.kuroda2019_adapter as adapter_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from tests.torchcell.adapters.test_vanacloig2022_adapter import (
    adapter_method_names,
    conf_methods,
)
from tests.torchcell.datasets.scerevisiae.test_kuroda2019 import _raw, _stand_in_checks
from torchcell.adapters.kuroda2019_adapter import ToleranceFactorKuroda2019Adapter
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datasets.scerevisiae.kuroda2019 import ToleranceFactorKuroda2019Dataset

CONF_DIR = osp.join(osp.dirname(osp.abspath(adapter_module.__file__)), "conf")
TOLERANCE_CONF = "tolerance_factor_kuroda2019_adapter.yaml"


def test_every_configured_method_exists_in_the_adapter_tables() -> None:
    node_names, edge_names = adapter_method_names()
    conf_nodes, conf_edges = conf_methods(osp.join(CONF_DIR, TOLERANCE_CONF))
    assert set(conf_nodes) <= node_names, set(conf_nodes) - node_names
    assert set(conf_edges) <= edge_names, set(conf_edges) - edge_names
    assert "environment response phenotype (chunked)" in conf_nodes
    assert "environment perturbation (chunked)" in conf_nodes
    assert "genotype (chunked)" in conf_nodes and "perturbation (chunked)" in conf_nodes
    assert "perturbation to genotype (chunked)" in conf_edges


class _Table:
    def __init__(self, columns: list[Any], data: list[Any]) -> None:
        self.columns = columns
        self.data = data


class _Recorder:
    """Stands in for ``wandb`` (the adapter logs a method table)."""

    Table = _Table

    def init(self) -> None:
        return None

    def log(self, payload: dict[str, Any]) -> None:
        return None


def _graph(
    adapter_cls: type[Any], dataset: Any
) -> tuple[dict[str, list[Any]], list[Any]]:
    """Every node the adapter emits, by label, and every edge."""
    adapter = adapter_cls(
        dataset=dataset,
        process_workers=1,
        io_workers=1,
        chunk_size=len(dataset),
        loader_batch_size=len(dataset),
    )
    try:
        nodes = list(adapter.get_nodes())
        edges = list(adapter.get_edges())
    finally:
        gc.unfreeze()
        dataset.close_lmdb()
    by_label: dict[str, list[Any]] = {}
    for node in nodes:
        by_label.setdefault(node.get_label(), []).append(node)
    return by_label, edges


def _references(by_label: dict[str, list[Any]]) -> list[dict[str, Any]]:
    return [
        json.loads(n.get_properties()["serialized_data"])
        for n in by_label["experiment reference"]
    ]


def _compounds(by_label: dict[str, list[Any]]) -> set[tuple[Any, Any, Any]]:
    return {
        (
            n.get_properties()["inchikey"],
            n.get_properties()["concentration_value"],
            n.get_properties()["concentration_unit"],
        )
        for n in by_label["environment perturbation"]
    }


def _perturbations(by_label: dict[str, list[Any]]) -> set[tuple[Any, Any]]:
    return {
        (
            n.get_properties()["perturbation_type"],
            n.get_properties()["systematic_gene_name"],
        )
        for n in by_label["perturbation"]
    }


def _genome(by_label: dict[str, list[Any]]) -> tuple[Any, Any]:
    (node,) = by_label["genome"]
    genome = json.loads(node.get_properties()["serialized_data"])
    return genome["strain"], genome["background"]["mating_type"]


def test_tolerance_adapter_emits_the_strain_resolved_nodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The 24 synthetic factors give 24 experiment nodes on ONE reference (1.0, the same
    strain without the alcohol) and one BY4741 genome node, a deletion per mutant
    genotype (17 records; the 7 wild-type records have none), the not-systematic name
    as released, and isobutanol at five doses and ethanol at two.
    """
    monkeypatch.delenv("TC_DATA_URL", raising=False)
    monkeypatch.setattr(cell_adapter_module, "wandb", _Recorder())
    _stand_in_checks(monkeypatch)
    dataset = ToleranceFactorKuroda2019Dataset(root=str(_raw(tmp_path, "tolerance")))
    assert len(dataset) == 24
    by_label, edges = _graph(ToleranceFactorKuroda2019Adapter, dataset)
    assert len(by_label["experiment"]) == 24
    (reference,) = _references(by_label)
    assert reference["experiment_reference_type"] == "strain_environment_response"
    assert reference["phenotype_reference"]["environment_response"] == 1.0
    assert reference["environment_reference"]["perturbations"] == []
    assert _genome(by_label) == ("BY4741", "a")
    assert _perturbations(by_label) == {
        ("barcoded_kanmx_deletion", "YAL001C"),
        ("released_identifier", "YMROB4W"),
        ("barcoded_kanmx_deletion", "YAL002W"),
        ("barcoded_kanmx_deletion", "YFL034C-A"),
        ("barcoded_kanmx_deletion", "YHR183W"),
        ("barcoded_kanmx_deletion", "YDR417C"),
        ("barcoded_kanmx_deletion", "YDR391C"),
        ("barcoded_kanmx_deletion", "YER040W"),
    }
    isobutanol = resolved_compound("isobutanol").inchikey
    ethanol = resolved_compound("ethanol").inchikey
    assert _compounds(by_label) == {
        (isobutanol, 0.6, "percent_v/v"),
        (isobutanol, 1.2, "percent_v/v"),
        (isobutanol, 1.4, "percent_v/v"),
        (isobutanol, 1.5, "percent_v/v"),
        (isobutanol, 1.6, "percent_v/v"),
        (ethanol, 8.0, "percent"),
        (ethanol, 9.0, "percent"),
    }
    phenotypes = by_label["environment response phenotype"]
    assert {p.get_properties()["measurement_type"] for p in phenotypes} == {
        "condition_growth_ratio"
    }
    assert len({ph.get_id() for ph in phenotypes}) == 24 + 1
    perturbation_edges = [e for e in edges if e.get_label() == "perturbation member of"]
    assert len(perturbation_edges) == 17


_INIT_CASES = [
    AdapterCase(
        ToleranceFactorKuroda2019Adapter,
        TOLERANCE_CONF,
        Shape("environment response phenotype", env_perturbation=True),
        ToleranceFactorKuroda2019Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs:
    17 node and 15 edge methods, the dataset ``dataset_adapter_map`` pairs it with, the
    worker / chunk sizes it was given, one ``wandb.init`` and its method table.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, adapter_module, monkeypatch)
