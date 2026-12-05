# tests/torchcell/adapters/test_mulleder2012_adapter.py
"""The Mulleder 2012 adapter conf enables only methods the CellAdapter has, and a real
scratch build of the loader projects onto the marker-resolved nodes.

A strain's markers are the perturbation nodes and its medium is the environment, so the
released marker labels and the per-strain supplemented media have to reach the graph.
"""

from __future__ import annotations

import gc
import json
import os.path as osp
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

import torchcell.adapters.cell_adapter as cell_adapter_module
import torchcell.adapters.mulleder2012_adapter as adapter_module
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
from tests.torchcell.datasets.scerevisiae.test_mulleder2012 import _root
from torchcell.adapters.mulleder2012_adapter import (
    AuxotrophyGrowthRateMulleder2012Adapter,
)
from torchcell.datasets.scerevisiae.mulleder2012 import (
    AuxotrophyGrowthRateMulleder2012Dataset,
)

CONF = osp.join(
    osp.dirname(osp.abspath(adapter_module.__file__)),
    "conf",
    "auxotrophy_growth_rate_mulleder2012_adapter.yaml",
)


def test_every_configured_method_exists_in_the_adapter_tables() -> None:
    node_names, edge_names = adapter_method_names()
    conf_nodes, conf_edges = conf_methods(CONF)
    assert set(conf_nodes) <= node_names, set(conf_nodes) - node_names
    assert set(conf_edges) <= edge_names, set(conf_edges) - edge_names
    assert "environment response phenotype (chunked)" in conf_nodes
    assert "environment perturbation (chunked)" not in conf_nodes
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


def test_adapter_emits_the_marker_resolved_nodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TC_DATA_URL", raising=False)
    monkeypatch.setattr(cell_adapter_module, "wandb", _Recorder())
    dataset = AuxotrophyGrowthRateMulleder2012Dataset(root=str(_root(tmp_path)))
    assert len(dataset) == 32
    adapter = AuxotrophyGrowthRateMulleder2012Adapter(
        dataset=dataset,
        process_workers=1,
        io_workers=1,
        chunk_size=32,
        loader_batch_size=32,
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
    # 16 strains x 2 media: 32 experiments, 16 genotypes (the prototroph's is empty),
    # and the two prototroph cells as the two references on one S288C genome node.
    assert len(by_label["experiment"]) == 32
    assert len({n.get_id() for n in by_label["genotype"]}) == 16
    # The loader types the paper's SM (YNB + glucose) with base_medium SD.
    references = [
        json.loads(n.get_properties()["serialized_data"])
        for n in by_label["experiment reference"]
    ]
    assert sorted(
        (
            r["experiment_reference_type"],
            r["environment_reference"]["media"]["base_medium"],
        )
        for r in references
    ) == [("environment_response", "SC"), ("environment_response", "SD")]
    assert len(by_label["genome"]) == 1
    genome = by_label["genome"][0].get_properties()
    assert (genome["strain"], genome["assembly_set"]) == (
        "S288C",
        "sgd_S288C_R64-4-1_20230830",
    )
    # Each marker label is served as released, once per record of each of its 8 strains:
    # 4 markers x 8 strains x 2 media = 64 nodes, 32 distinct (marker, strain) ids.
    perturbations = by_label["perturbation"]
    assert Counter(
        p.get_properties()["systematic_gene_name"] for p in perturbations
    ) == {"his3": 16, "leu2": 16, "met15": 16, "ura3": 16}
    assert {p.get_properties()["perturbation_type"] for p in perturbations} == {
        "released_identifier"
    }
    assert len({p.get_id() for p in perturbations}) == 32
    # One SC medium and one SM per marker combination (the prototroph's unsupplemented).
    media = {n.get_id(): n.get_properties()["name"] for n in by_label["media"]}
    assert len(media) == 17
    assert sum(name.startswith("SC ") for name in media.values()) == 1
    assert sum(name.startswith("SM ") for name in media.values()) == 16
    assert "temperature" not in by_label
    assert "environment perturbation" not in by_label
    phenotypes = by_label["environment response phenotype"]
    assert len(phenotypes) == 32 + 2
    assert {p.get_properties()["measurement_type"] for p in phenotypes} == {
        "growth_rate"
    }
    assert {p.get_properties()["assay_type"] for p in phenotypes} == {
        "liquid_od_growth"
    }
    edge_counts = Counter(e.get_label() for e in edges)
    assert edge_counts["perturbation member of"] == 64
    assert edge_counts["experiment member of"] == 32
    assert edge_counts["experiment reference of"] == 32
    assert edge_counts["media member of"] == 32


_INIT_CASES = [
    AdapterCase(
        AuxotrophyGrowthRateMulleder2012Adapter,
        "auxotrophy_growth_rate_mulleder2012_adapter.yaml",
        Shape("environment response phenotype"),
        AuxotrophyGrowthRateMulleder2012Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs,
    the dataset ``dataset_adapter_map`` pairs it with, the worker / chunk sizes it was
    given, one ``wandb.init`` and its method table.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, adapter_module, monkeypatch)
