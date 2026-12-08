# tests/torchcell/adapters/test_decourty2021_pleiotropy_corrected_adapter.py
# [[tests.torchcell.adapters.test_decourty2021_pleiotropy_corrected_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_decourty2021_pleiotropy_corrected_adapter.py
"""``torchcell/adapters/decourty2021_pleiotropy_corrected_adapter.py``: the conf it loads and the graph it emits over
records shaped as the Decourty 2021 loader builds them (Supplementary Table S5).
"""

from __future__ import annotations

import gc
from collections.abc import Iterator

import pytest

import torchcell.adapters.cell_adapter as cell_adapter_module
import torchcell.adapters.decourty2021_pleiotropy_corrected_adapter as adapter_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    assert_construction,
    assert_missing_conf,
)
from tests.torchcell.adapters._decourty2021_adapter_cases import (
    SHAPE,
    assert_deletion_screen_graph,
)
from tests.torchcell.adapters._sga_adapter_harness import FixedDatetime, WandbRecorder
from torchcell.adapters.decourty2021_pleiotropy_corrected_adapter import (
    DmiPleiotropyCorrectedDecourty2021Adapter,
)
from torchcell.datasets.scerevisiae.decourty2021 import (
    DmiPleiotropyCorrectedDecourty2021Dataset,
)

NAME = "DmiPleiotropyCorrectedDecourty2021Dataset"
CASE = AdapterCase(
    DmiPleiotropyCorrectedDecourty2021Adapter,
    "dmi_pleiotropy_corrected_decourty2021_adapter.yaml",
    SHAPE,
    DmiPleiotropyCorrectedDecourty2021Dataset,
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
    """The class loads ``conf/dmi_pleiotropy_corrected_decourty2021_adapter.yaml``: 17 node and 15 edge
    methods, the gene-keyed genotype, perturbation and environment-perturbation nodes,
    the ``gene interaction phenotype`` method its dataset's experiment class needs,
    factor 1.0 on every chunked method, and ``dataset_adapter_map`` pairs it with
    ``DmiPleiotropyCorrectedDecourty2021Dataset``.
    """
    assert_construction(CASE, monkeypatch, capsys)


def test_init_refuses_a_missing_conf_before_wandb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert_missing_conf(CASE, adapter_module, monkeypatch)


def test_deletion_screens_emit_a_closed_graph_with_released_names(
    recorder: WandbRecorder,
) -> None:
    assert_deletion_screen_graph(DmiPleiotropyCorrectedDecourty2021Adapter, NAME)
    assert recorder.init_calls == 1
