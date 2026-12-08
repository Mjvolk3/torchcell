# tests/torchcell/adapters/test_roy2018_adapter.py
"""The Roy 2018 adapter conf enables only methods the CellAdapter has, and a real
scratch build of the loader projects onto the nodes its records need.

The SEC14 variant is a named allele and NPPM is a compound node with a dose, so both
have to reach the graph; the reference reading is a typed gap and stays one.
"""

from __future__ import annotations

import gc
import json
import os.path as osp
from pathlib import Path
from typing import Any

import pytest

import torchcell.adapters.cell_adapter as cell_adapter_module
import torchcell.adapters.roy2018_adapter as adapter_module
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
from tests.torchcell.datasets.scerevisiae.test_roy2018 import (
    FAKE_SECONDS,
    FAKE_WELLS,
    fake_mirror,  # noqa: F401  (pytest fixture, used by name)
)
from torchcell.adapters.roy2018_adapter import Sec14GrowthRoy2018Adapter
from torchcell.datasets.scerevisiae import roy2018 as m
from torchcell.datasets.scerevisiae.roy2018 import Sec14GrowthRoy2018Dataset

CONF = osp.join(
    osp.dirname(osp.abspath(adapter_module.__file__)),
    "conf",
    "sec14_growth_roy2018_adapter.yaml",
)


def test_every_configured_method_exists_in_the_adapter_tables() -> None:
    node_names, edge_names = adapter_method_names()
    conf_nodes, conf_edges = conf_methods(CONF)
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


def test_adapter_emits_the_nodes_of_the_fake_table(
    fake_mirror: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The 4 wells x 2 cycles give 8 experiment nodes, one reference per (cycle, NPPM)
    on ONE DHY214 genome node with a gapped reading, the named SEC14 allele of the two
    variant wells, and NPPM 4130-1276 at 8 uM.
    """
    monkeypatch.delenv("TC_DATA_URL", raising=False)
    monkeypatch.setattr(cell_adapter_module, "wandb", _Recorder())
    n_records = len(FAKE_WELLS) * len(FAKE_SECONDS)
    dataset = Sec14GrowthRoy2018Dataset(root=str(fake_mirror / m.DATASET_ROOT_REL))
    assert len(dataset) == n_records == 8
    adapter = Sec14GrowthRoy2018Adapter(
        dataset=dataset,
        process_workers=1,
        io_workers=1,
        chunk_size=n_records,
        loader_batch_size=n_records,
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
    assert len(by_label["experiment"]) == 8
    # Two cycles x {NPPM, no chemical}.
    assert len(by_label["experiment reference"]) == 4
    references = [
        json.loads(n.get_properties()["serialized_data"])
        for n in by_label["experiment reference"]
    ]
    assert {r["phenotype_reference"]["environment_response"] for r in references} == {
        None
    }
    assert len(by_label["genome"]) == 1
    genome = json.loads(by_label["genome"][0].get_properties()["serialized_data"])
    assert genome["strain"] == "DHY214"
    perturbations = by_label["perturbation"]
    assert {n.get_properties()["perturbation_type"] for n in perturbations} == {
        "named_allele"
    }
    assert {n.get_properties()["systematic_gene_name"] for n in perturbations} == {
        "YMR079W"
    }
    compounds = {
        (
            n.get_properties()["concentration_value"],
            n.get_properties()["concentration_unit"],
        )
        for n in by_label["environment perturbation"]
    }
    assert compounds == {(8.0, "uM")}
    phenotypes = by_label["environment response phenotype"]
    assert {p.get_properties()["measurement_type"] for p in phenotypes} == {
        "optical_density"
    }
    experiment_values = sorted(
        p.get_properties()["environment_response"]
        for p in phenotypes
        if p.get_properties()["environment_response"] is not None
    )
    assert experiment_values == sorted(v for well in FAKE_WELLS for v in well[1:])
    # The two variant wells at two cycles each carry one perturbation edge; EV has none.
    perturbation_edges = [e for e in edges if e.get_label() == "perturbation member of"]
    n_variant_wells = sum(1 for well in FAKE_WELLS if "-EV" not in well[0])
    assert len(perturbation_edges) == n_variant_wells * len(FAKE_SECONDS)


_INIT_CASES = [
    AdapterCase(
        Sec14GrowthRoy2018Adapter,
        "sec14_growth_roy2018_adapter.yaml",
        Shape("environment response phenotype", env_perturbation=True),
        Sec14GrowthRoy2018Dataset,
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
