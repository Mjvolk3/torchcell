# tests/torchcell/adapters/test_tengolics2024_adapter.py
# [[tests.torchcell.adapters.test_tengolics2024_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_tengolics2024_adapter.py
"""``torchcell.adapters.tengolics2024_adapter`` constructor tests on name-only datasets.

The three adapters add no node or edge builder of their own; what each adds is the conf
it loads (the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The checks
are ``_adapter_init_harness``'s: the exact conf rebuilt from the dataset's graph shape,
the wiring, and the refusal of a missing conf.
"""

from __future__ import annotations

import pytest

import torchcell.adapters.tengolics2024_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.tengolics2024_adapter import (
    AminoAcidTengolics2024Adapter,
    TcaMetaboliteTengolics2024Adapter,
    UntargetedMetabolomeTengolics2024Adapter,
)
from torchcell.datasets.scerevisiae.tengolics2024 import (
    AminoAcidTengolics2024Dataset,
    TcaMetaboliteTengolics2024Dataset,
    UntargetedMetabolomeTengolics2024Dataset,
)

_INIT_CASES = [
    AdapterCase(
        AminoAcidTengolics2024Adapter,
        "amino_acid_tengolics2024_adapter.yaml",
        Shape("metabolite phenotype", perturbation=False),
        AminoAcidTengolics2024Dataset,
    ),
    AdapterCase(
        UntargetedMetabolomeTengolics2024Adapter,
        "untargeted_metabolome_tengolics2024_adapter.yaml",
        Shape("metabolite phenotype", perturbation=False),
        UntargetedMetabolomeTengolics2024Dataset,
    ),
    AdapterCase(
        TcaMetaboliteTengolics2024Adapter,
        "tca_metabolite_tengolics2024_adapter.yaml",
        Shape("metabolite phenotype", perturbation=False),
        TcaMetaboliteTengolics2024Dataset,
    ),
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf each constructor loads is exactly the one its dataset's shape needs.

    All three stores serve ``metabolite phenotype`` with a gene-keyed genotype and NO
    perturbation nodes (each isolate carries ~5,000), and no environment perturbation
    (every culture is liquid SD at 25 C).

    Each adapter is checked against the dataset ``dataset_adapter_map`` pairs it with,
    the conf order is the registration order, no edge dangles, every chunked entity
    node is linked and the phenotype method matches the dataset's ``experiment_class``.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
