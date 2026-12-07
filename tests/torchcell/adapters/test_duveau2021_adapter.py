# tests/torchcell/adapters/test_duveau2021_adapter.py
# [[tests.torchcell.adapters.test_duveau2021_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_duveau2021_adapter.py
"""``torchcell.adapters.duveau2021_adapter`` constructor tests on a name-only fake dataset.

Neither adapter adds a node or edge builder of its own; what each adds is the conf it
loads (the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected
conf is rebuilt from the dataset's graph shape by ``_adapter_init_harness.expected_conf``:
a promoter-activity phenotype and the reporter plus called variants as perturbation
nodes, with NO environment-perturbation lane, since no record edits the medium.
"""

from __future__ import annotations

import pytest

import torchcell.adapters.duveau2021_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.duveau2021_adapter import (
    PromoterActivityEmsDuveau2021Adapter,
    PromoterActivitySingleSiteDuveau2021Adapter,
)
from torchcell.datasets.scerevisiae.duveau2021 import (
    PromoterActivityEmsDuveau2021Dataset,
    PromoterActivitySingleSiteDuveau2021Dataset,
)

_SHAPE = Shape("promoter activity phenotype", perturbation=True)
_INIT_CASES = [
    AdapterCase(
        PromoterActivitySingleSiteDuveau2021Adapter,
        "promoter_activity_single_site_duveau2021_adapter.yaml",
        _SHAPE,
        PromoterActivitySingleSiteDuveau2021Dataset,
    ),
    AdapterCase(
        PromoterActivityEmsDuveau2021Adapter,
        "promoter_activity_ems_duveau2021_adapter.yaml",
        _SHAPE,
        PromoterActivityEmsDuveau2021Dataset,
    ),
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf each constructor loads is exactly the one its dataset's shape needs:
    the promoter-activity phenotype and its reference, perturbation nodes, no
    environment-perturbation method, and ``memory_reduction_factor`` 1.0 on every
    chunked method, checked against the dataset ``dataset_adapter_map`` pairs it with.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
