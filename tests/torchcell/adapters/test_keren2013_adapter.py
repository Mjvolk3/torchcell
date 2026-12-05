# tests/torchcell/adapters/test_keren2013_adapter.py
# [[tests.torchcell.adapters.test_keren2013_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_keren2013_adapter.py
"""``torchcell.adapters.keren2013_adapter`` constructor tests on a name-only fake dataset.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness.expected_conf``: a
promoter activity phenotype, the two integrated reporter constructs as first-class
perturbation nodes, and the environment-perturbation lane, since two of the ten
conditions add a 1 M osmolyte to the medium.
"""

from __future__ import annotations

import pytest

import torchcell.adapters.keren2013_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.keren2013_adapter import PromoterReporterKeren2013Adapter
from torchcell.datasets.scerevisiae.keren2013 import PromoterReporterKeren2013Dataset

_INIT_CASES = [
    AdapterCase(
        PromoterReporterKeren2013Adapter,
        "promoter_reporter_keren2013_adapter.yaml",
        Shape("promoter activity phenotype", perturbation=True, env_perturbation=True),
        PromoterReporterKeren2013Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    ``PromoterReporterKeren2013Adapter`` loads
    ``conf/promoter_reporter_keren2013_adapter.yaml``: the promoter activity phenotype
    and its reference, perturbation nodes for the reporter constructs, the
    environment-perturbation pair, and ``memory_reduction_factor`` 1.0 on every chunked
    method, checked against the dataset ``dataset_adapter_map`` pairs it with.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
