# tests/torchcell/adapters/test_chong2015_protein_abundance_adapter.py
# [[tests.torchcell.adapters.test_chong2015_protein_abundance_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_chong2015_protein_abundance_adapter.py
"""Chong 2015 ``protein_abundance_chong2015`` adapter: the constructor loads exactly the conf the store's
shape needs, and the genotype, drug and temperature nodes every Chong 2015 store shares
carry what the stores depend on.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

import torchcell.adapters.chong2015_protein_abundance_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.chong2015_protein_abundance_adapter import (
    ProteinAbundanceChong2015Adapter,
)
from torchcell.datasets.scerevisiae import chong2015 as c
from torchcell.datasets.scerevisiae.chong2015 import ProteinAbundanceChong2015Dataset
from torchcell.knowledge_graphs.dataset_adapter_map import dataset_adapter_map

_CASE = AdapterCase(
    ProteinAbundanceChong2015Adapter,
    "protein_abundance_chong2015_adapter.yaml",
    Shape("protein abundance phenotype", env_perturbation=True),
    ProteinAbundanceChong2015Dataset,
)


def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The conf is 17 node and 15 edge methods: a gene-keyed genotype with its
    perturbation nodes, environment-perturbation nodes for the drug screens, and the
    ``protein abundance phenotype`` class.
    """
    assert_construction(_CASE, monkeypatch, capsys)


def test_init_refuses_a_missing_conf_before_wandb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(_CASE, _init_module, monkeypatch)


def test_the_build_pairs_the_dataset_with_this_adapter() -> None:
    assert (
        dataset_adapter_map[ProteinAbundanceChong2015Dataset]
        is ProteinAbundanceChong2015Adapter
    )
    assert ProteinAbundanceChong2015Adapter.__mro__[1] is CellAdapter


def _experiment(label: str) -> SimpleNamespace:
    screen = c.SCREEN_BY_LABEL[label]
    return SimpleNamespace(
        genotype=c.genotype("YAL001C", "TFC3", screen),
        environment=c.environment(screen),
    )


def test_the_tagged_allele_and_the_rpd3_deletion_are_perturbation_nodes() -> None:
    """A wild-type screen serves the GFP allele; an rpd3 screen the deletion as well."""
    handler = cast(Any, CellAdapter._perturbation_node).__wrapped__
    adapter = CellAdapter.__new__(CellAdapter)
    (tagged,) = handler(
        adapter, {"experiment": _experiment("WT1")}, "perturbation (chunked)"
    )
    assert tagged.get_label() == "perturbation"
    props = tagged.get_properties()
    assert props["systematic_gene_name"] == "YAL001C"
    assert props["perturbation_type"] == "marked_allele"
    both = handler(
        adapter, {"experiment": _experiment("rpd3D_1")}, "perturbation (chunked)"
    )
    assert [n.get_properties()["systematic_gene_name"] for n in both] == [
        "YAL001C",
        "YNL330C",
    ]


def test_only_drug_screens_emit_an_environment_perturbation() -> None:
    """The nine rapamycin and three hydroxyurea screens carry one drug each."""
    with_drug = [
        label
        for label in c.SCREEN_LABELS
        if c.environment(c.SCREEN_BY_LABEL[label]).perturbations
    ]
    assert len(with_drug) == 12
    assert {label[:2] for label in with_drug} == {"HU", "RA"}
    (drug,) = c.environment(c.SCREEN_BY_LABEL["RAP60"]).perturbations
    props = CellAdapter._environment_perturbation_node_from(drug).get_properties()
    assert props["perturbation_type"] == "small_molecule"
    assert props["concentration_value"] == 0.2


def test_the_gapped_temperature_emits_no_node_and_no_edge() -> None:
    """The release states no temperature, so the enabled methods write nothing."""
    adapter = CellAdapter.__new__(CellAdapter)
    data = {"experiment": _experiment("WT1")}
    node = cast(Any, CellAdapter._temperature_node).__wrapped__
    edge = cast(Any, CellAdapter._temperature_to_environment_edge).__wrapped__
    assert node(adapter, data, "temperature (chunked)") == []
    assert edge(adapter, data, "temperature to environment (chunked)") == []
