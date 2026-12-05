# tests/torchcell/adapters/test_breker2013_localization_adapter.py
# [[tests.torchcell.adapters.test_breker2013_localization_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_breker2013_localization_adapter.py
"""``torchcell.adapters.breker2013_localization_adapter`` constructor tests on a name-only fake dataset.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness.expected_conf``: the
GFP fusion as a first-class perturbation node, the environment-perturbation lane (the
DTT and H2O2 column groups add a compound to SD), and a protein localization phenotype.
"""

from __future__ import annotations

import pytest

import torchcell.adapters.breker2013_localization_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.breker2013_localization_adapter import (
    ProteinLocalizationBreker2013Adapter,
)
from torchcell.datasets.scerevisiae.breker2013 import (
    ProteinLocalizationBreker2013Dataset,
)

_INIT_CASES = [
    AdapterCase(
        ProteinLocalizationBreker2013Adapter,
        "protein_localization_breker2013_adapter.yaml",
        Shape("protein localization phenotype", env_perturbation=True),
        ProteinLocalizationBreker2013Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    ``ProteinLocalizationBreker2013Adapter`` loads
    ``conf/protein_localization_breker2013_adapter.yaml``: the phenotype leaf and its
    reference, perturbation and environment-perturbation nodes, and
    ``memory_reduction_factor`` 1.0 on every chunked method, checked against the
    dataset ``dataset_adapter_map`` pairs it with.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
