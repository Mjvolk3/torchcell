# tests/torchcell/adapters/test_newman2006_adapter.py
# [[tests.torchcell.adapters.test_newman2006_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_newman2006_adapter.py
"""``torchcell.adapters.newman2006_adapter`` constructor tests on a name-only fake dataset.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness.expected_conf``: a
protein-abundance phenotype, a GFP-fusion perturbation per genotype, and no
environment perturbation.
"""

from __future__ import annotations

import pytest
import yaml

import torchcell.adapters.newman2006_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.newman2006_adapter import ProteinAbundanceNewman2006Adapter
from torchcell.datasets.scerevisiae.newman2006 import ProteinAbundanceNewman2006Dataset

CASE = AdapterCase(
    ProteinAbundanceNewman2006Adapter,
    "protein_abundance_newman2006_adapter.yaml",
    Shape("protein abundance phenotype"),
    ProteinAbundanceNewman2006Dataset,
)


def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``conf/protein_abundance_newman2006_adapter.yaml``: 15 node and 13 edge methods.

    The phenotype method matches the dataset's ``experiment_class``, the perturbation
    node and its genotype edge are enabled, no environment perturbation method is, and
    memory_reduction_factor is 1.0 on every chunked method. The adapter keeps the
    dataset and the worker / chunk sizes it was given, calls ``wandb.init`` once and
    logs the method table; nothing is printed.
    """
    assert_construction(CASE, monkeypatch, capsys)


def test_init_refuses_a_missing_conf_before_wandb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(CASE, _init_module, monkeypatch)


def test_a_conf_that_is_not_a_mapping_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A conf whose top level is a list raises ``TypeError`` naming the path."""
    monkeypatch.setattr(yaml, "safe_load", lambda file: ["not", "a map"])
    with pytest.raises(
        TypeError, match="protein_abundance_newman2006_adapter.yaml is not a mapping$"
    ):
        ProteinAbundanceNewman2006Adapter(
            dataset=None,  # type: ignore[arg-type]
            process_workers=1,
            io_workers=1,
        )
