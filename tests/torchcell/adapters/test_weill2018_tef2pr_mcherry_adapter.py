# tests/torchcell/adapters/test_weill2018_tef2pr_mcherry_adapter.py
# [[tests.torchcell.adapters.test_weill2018_tef2pr_mcherry_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_weill2018_tef2pr_mcherry_adapter.py
"""``torchcell.adapters.weill2018_tef2pr_mcherry_adapter`` constructor tests on a name-only fake dataset.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The dataset is
``SimpleNamespace(name="FakeDataset")``; ``wandb`` and ``datetime`` in ``cell_adapter``
are replaced by the recorder and the pinned clock of ``_sga_adapter_harness``. The
expected conf is rebuilt from the dataset's graph shape by
``_adapter_init_harness.expected_conf``.
"""

from __future__ import annotations

import pytest

import torchcell.adapters.weill2018_tef2pr_mcherry_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.weill2018_tef2pr_mcherry_adapter import (
    ProteinAbundanceTef2prMcherryWeill2018Adapter,
)
from torchcell.datasets.scerevisiae.weill2018 import (
    ProteinAbundanceTef2prMcherryWeill2018Dataset,
)

_INIT_CASES = [
    AdapterCase(
        ProteinAbundanceTef2prMcherryWeill2018Adapter,
        "protein_abundance_tef2pr_mcherry_weill2018_adapter.yaml",
        Shape("protein abundance phenotype"),
        ProteinAbundanceTef2prMcherryWeill2018Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    The adapter loads ``conf/protein_abundance_tef2pr_mcherry_weill2018_adapter.yaml``:
    15 node and 13 edge methods (``protein abundance phenotype``; gene-keyed genotype;
    perturbation nodes; memory_reduction_factor 1.0 on every chunked method). It is
    checked against the dataset ``dataset_adapter_map`` pairs it with, keeps the dataset
    and the worker / chunk sizes it was given, calls ``wandb.init`` once and logs the
    method table; nothing is printed.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
