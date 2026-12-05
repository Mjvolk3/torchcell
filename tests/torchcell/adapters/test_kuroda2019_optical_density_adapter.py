# tests/torchcell/adapters/test_kuroda2019_optical_density_adapter.py
"""The Kuroda 2019 OD600 adapter conf enables only methods the CellAdapter has, and a
real scratch build of the loader projects onto the strain-resolved nodes.

The 0% isobutanol readings are a measured base condition, so half the records carry no
environment perturbation and the other half one isobutanol node.
"""

from __future__ import annotations

import os.path as osp
from pathlib import Path

import pytest

import torchcell.adapters.cell_adapter as cell_adapter_module
import torchcell.adapters.kuroda2019_optical_density_adapter as adapter_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from tests.torchcell.adapters.test_kuroda2019_adapter import (
    _compounds,
    _genome,
    _graph,
    _perturbations,
    _Recorder,
    _references,
)
from tests.torchcell.adapters.test_vanacloig2022_adapter import (
    adapter_method_names,
    conf_methods,
)
from tests.torchcell.datasets.scerevisiae.test_kuroda2019 import _raw, _stand_in_checks
from torchcell.adapters.kuroda2019_optical_density_adapter import (
    OpticalDensityKuroda2019Adapter,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datasets.scerevisiae.kuroda2019 import OpticalDensityKuroda2019Dataset

OD_CONF = "optical_density_kuroda2019_adapter.yaml"
CONF = osp.join(osp.dirname(osp.abspath(adapter_module.__file__)), "conf", OD_CONF)


def test_every_configured_method_exists_in_the_adapter_tables() -> None:
    node_names, edge_names = adapter_method_names()
    conf_nodes, conf_edges = conf_methods(CONF)
    assert set(conf_nodes) <= node_names, set(conf_nodes) - node_names
    assert set(conf_edges) <= edge_names, set(conf_edges) - edge_names
    assert "environment response phenotype (chunked)" in conf_nodes
    assert "environment perturbation (chunked)" in conf_nodes
    assert "genotype (chunked)" in conf_nodes and "perturbation (chunked)" in conf_nodes
    assert "perturbation to genotype (chunked)" in conf_edges


def test_od_adapter_emits_the_strain_resolved_nodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The 14 synthetic readings give 14 experiment nodes on two references (the
    BY4741/WT row's OD600 without and with isobutanol), a deletion per mutant genotype
    (12 records; the 2 wild-type records have none), and isobutanol at 1.4% (v/v) as
    the only compound: the 0% records carry no environment perturbation.
    """
    monkeypatch.delenv("TC_DATA_URL", raising=False)
    monkeypatch.setattr(cell_adapter_module, "wandb", _Recorder())
    _stand_in_checks(monkeypatch)
    dataset = OpticalDensityKuroda2019Dataset(root=str(_raw(tmp_path, "optical")))
    assert len(dataset) == 14
    by_label, edges = _graph(OpticalDensityKuroda2019Adapter, dataset)
    assert len(by_label["experiment"]) == 14
    references = _references(by_label)
    assert {r["experiment_reference_type"] for r in references} == {
        "strain_environment_response"
    }
    assert sorted(
        (
            r["phenotype_reference"]["environment_response"],
            len(r["environment_reference"]["perturbations"]),
        )
        for r in references
    ) == [(3.0, 1), (6.0, 0)]
    assert _genome(by_label) == ("BY4741", "a")
    assert _perturbations(by_label) == {
        ("barcoded_kanmx_deletion", "YAL001C"),
        ("released_identifier", "YMROB4W"),
        ("barcoded_kanmx_deletion", "YAL002W"),
        ("barcoded_kanmx_deletion", "YFL034C-A"),
        ("barcoded_kanmx_deletion", "YAR044W"),
    }
    assert _compounds(by_label) == {
        (resolved_compound("isobutanol").inchikey, 1.4, "percent_v/v")
    }
    # 7 treated records and the treated reference; the 7 untreated records add none
    assert len(by_label["environment perturbation"]) == 7 + 1
    phenotypes = by_label["environment response phenotype"]
    assert {p.get_properties()["measurement_type"] for p in phenotypes} == {
        "optical_density"
    }
    assert len({ph.get_id() for ph in phenotypes}) == 14 + 2
    perturbation_edges = [e for e in edges if e.get_label() == "perturbation member of"]
    assert len(perturbation_edges) == 12


_INIT_CASES = [
    AdapterCase(
        OpticalDensityKuroda2019Adapter,
        OD_CONF,
        Shape("environment response phenotype", env_perturbation=True),
        OpticalDensityKuroda2019Dataset,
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
