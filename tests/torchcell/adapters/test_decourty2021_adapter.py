# tests/torchcell/adapters/test_decourty2021_adapter.py
# [[tests.torchcell.adapters.test_decourty2021_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_decourty2021_adapter.py
"""``torchcell/adapters/decourty2021_adapter.py``: the conf it loads and the graph it emits over
records shaped as the Decourty 2021 loader builds them (Supplementary Table S3).
"""

from __future__ import annotations

import gc
from collections.abc import Iterator

import pytest

import torchcell.adapters.cell_adapter as cell_adapter_module
import torchcell.adapters.decourty2021_adapter as adapter_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    assert_construction,
    assert_missing_conf,
)
from tests.torchcell.adapters._decourty2021_adapter_cases import (
    SHAPE,
    assert_deletion_screen_graph,
    experiment,
    graph,
    props,
    query,
)
from tests.torchcell.adapters._sga_adapter_harness import FixedDatetime, WandbRecorder
from torchcell.adapters.decourty2021_adapter import DmiDecourty2021Adapter
from torchcell.datasets.scerevisiae.decourty2021 import DmiDecourty2021Dataset

NAME = "DmiDecourty2021Dataset"
CASE = AdapterCase(
    DmiDecourty2021Adapter,
    "dmi_decourty2021_adapter.yaml",
    SHAPE,
    DmiDecourty2021Dataset,
)


@pytest.fixture(autouse=True)
def _unfreeze_gc() -> Iterator[None]:
    """The adapter and its loader call ``gc.freeze()``; undo it for later tests."""
    yield
    gc.unfreeze()


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> WandbRecorder:
    rec = WandbRecorder()
    monkeypatch.setattr(cell_adapter_module, "wandb", rec)
    monkeypatch.setattr(cell_adapter_module, "datetime", FixedDatetime)
    return rec


def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The class loads ``conf/dmi_decourty2021_adapter.yaml``: 17 node and 15 edge
    methods, the gene-keyed genotype, perturbation and environment-perturbation nodes,
    the ``gene interaction phenotype`` method its dataset's experiment class needs,
    factor 1.0 on every chunked method, and ``dataset_adapter_map`` pairs it with
    ``DmiDecourty2021Dataset``.
    """
    assert_construction(CASE, monkeypatch, capsys)


def test_init_refuses_a_missing_conf_before_wandb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert_missing_conf(CASE, adapter_module, monkeypatch)


def test_deletion_screens_emit_a_closed_graph_with_released_names(
    recorder: WandbRecorder,
) -> None:
    assert_deletion_screen_graph(DmiDecourty2021Adapter, NAME)
    assert recorder.init_calls == 1


def test_tet_off_screen_adds_the_doxycycline_perturbation(
    recorder: WandbRecorder,
) -> None:
    """A Tet-off query's culture carries doxycycline at 10 ug/mL beside the two
    selection drugs, and its query is a conditional allele on the released ORF.
    """
    experiments = [
        experiment(
            NAME, query("YGR158C", "MTR3", "TETO2"), ("YAL002W", "VPS8", "DEL"), 0.25
        )
    ]
    nodes, edges = graph(DmiDecourty2021Adapter, NAME, experiments)
    assert {
        (p["systematic_gene_name"], p["perturbation_type"])
        for p in props(nodes, "perturbation")
    } == {("YGR158C", "conditional_allele"), ("YAL002W", "barcoded_kanmx_deletion")}
    doses = {
        (p["concentration_value"], p["concentration_unit"])
        for p in props(nodes, "environment perturbation")
    }
    assert doses == {(0.2, "g/L"), (None, None), (10.0, "ug/mL")}
    ids = {n.get_id() for n in nodes}
    assert all(e.get_source_id() in ids and e.get_target_id() in ids for e in edges)
