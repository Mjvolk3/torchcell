# tests/torchcell/adapters/test_taniguchi2010_adapter.py
# [[tests.torchcell.adapters.test_taniguchi2010_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_taniguchi2010_adapter.py
"""``torchcell/adapters/taniguchi2010_adapter.py``: the conf it loads, the gate's view
of it, the phenotype node a real Table S6 row projects, and (``--data``) the graph it
emits from its dev-tree LMDB.

Taniguchi 2010 YFP-library protein copy numbers: 1,018 strains of DY330,
ProteinFluorescenceExperiment. Every genotype carries the Venus fusion, so the
bacterial-perturbation pair is enabled; one medium with no added compound, so the
environment-perturbation pair is not.
"""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
from typing import Any, cast

import pytest

import torchcell.datasets.ecoli.taniguchi2010 as loader
from tests.torchcell.adapters._adapter_init_harness import (
    assert_construction,
    assert_missing_conf,
)
from tests.torchcell.adapters._bacterial_adapter_cases import (
    adapter_module,
    assert_conf_registered_and_declared,
    assert_dev_store_graph,
    assert_gate_resolves_own_files,
    case_for,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.ecoli.taniguchi2010 import ProteinCopyNumberTaniguchi2010Dataset

CASE = case_for(ProteinCopyNumberTaniguchi2010Dataset)
#: Table S6's values for one strain, as the loader's row model holds them.
ROW = loader.StrainRow(
    gene_name="adk", b_number="b0474", mean=1071.5, mean_err=12.25, sd=410.0
)


def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert_construction(CASE.case, monkeypatch, capsys)


def test_init_refuses_a_missing_conf_before_wandb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert_missing_conf(CASE.case, adapter_module(CASE), monkeypatch)


def test_conf_methods_are_registered_and_their_classes_declared() -> None:
    assert_conf_registered_and_declared(CASE)


def test_kg_manifest_resolves_the_dataset_to_its_own_module_and_conf() -> None:
    assert_gate_resolves_own_files(CASE)


def _sha(model: Any) -> str:
    return hashlib.sha256(json.dumps(model.model_dump()).encode("utf-8")).hexdigest()


def test_phenotype_node_projects_the_released_mean_sd_and_bootstrap_error() -> None:
    """The standard error is the released bootstrap error, not SD / sqrt(n): the cell
    count is a typed gap, so ``n_samples`` projects as None.
    """
    phenotype = loader.phenotype(ROW)
    handler = cast(Any, CellAdapter._protein_fluorescence_phenotype_node).__wrapped__
    node = handler(
        CellAdapter.__new__(CellAdapter),
        {"experiment": SimpleNamespace(phenotype=phenotype)},
        "protein fluorescence phenotype (chunked)",
    )
    pid = _sha(phenotype)
    assert (node.get_id(), node.get_label()) == (pid, "protein fluorescence phenotype")
    props = node.get_properties()
    assert {
        name: props[name]
        for name in (
            "protein_fluorescence",
            "protein_fluorescence_se",
            "protein_fluorescence_uncertainty",
            "protein_fluorescence_uncertainty_type",
            "n_samples",
            "sample_unit",
            "quantity",
            "tagged_protein",
            "reporter_gene",
            "readout",
            "signal_units",
        )
    } == {
        "protein_fluorescence": 1071.5,
        "protein_fluorescence_se": 12.25,
        "protein_fluorescence_uncertainty": 410.0,
        "protein_fluorescence_uncertainty_type": "sample_sd",
        "n_samples": None,
        "sample_unit": "cell",
        "quantity": "total_intensity_per_cell",
        "tagged_protein": "b0474",
        "reporter_gene": "Venus",
        "readout": "microscopy_fluorescence",
        "signal_units": loader.SIGNAL_UNITS,
    }


@pytest.mark.data
def test_dev_store_emits_a_closed_declared_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert_dev_store_graph(CASE, monkeypatch)
