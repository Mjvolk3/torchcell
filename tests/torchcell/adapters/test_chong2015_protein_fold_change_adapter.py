# tests/torchcell/adapters/test_chong2015_protein_fold_change_adapter.py
# [[tests.torchcell.adapters.test_chong2015_protein_fold_change_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_chong2015_protein_fold_change_adapter.py
"""Chong 2015 ``protein_fold_change_chong2015`` adapter: the constructor loads exactly the conf the store's
shape needs.
"""

from __future__ import annotations

import pytest

import torchcell.adapters.chong2015_protein_fold_change_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.chong2015_protein_fold_change_adapter import (
    ProteinFoldChangeChong2015Adapter,
)
from torchcell.datasets.scerevisiae.chong2015 import ProteinFoldChangeChong2015Dataset
from torchcell.knowledge_graphs.dataset_adapter_map import dataset_adapter_map

_CASE = AdapterCase(
    ProteinFoldChangeChong2015Adapter,
    "protein_fold_change_chong2015_adapter.yaml",
    Shape("protein fold change phenotype", env_perturbation=True),
    ProteinFoldChangeChong2015Dataset,
)


def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The conf is 17 node and 15 edge methods: a gene-keyed genotype with its
    perturbation nodes, environment-perturbation nodes for the drug screens, and the
    ``protein fold change phenotype`` class.
    """
    assert_construction(_CASE, monkeypatch, capsys)


def test_init_refuses_a_missing_conf_before_wandb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(_CASE, _init_module, monkeypatch)


def test_the_build_pairs_the_dataset_with_this_adapter() -> None:
    assert (
        dataset_adapter_map[ProteinFoldChangeChong2015Dataset]
        is ProteinFoldChangeChong2015Adapter
    )
    assert ProteinFoldChangeChong2015Adapter.__mro__[1] is CellAdapter
