# tests/torchcell/adapters/test_sharifpoor2012_adapter.py
# [[tests.torchcell.adapters.test_sharifpoor2012_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_sharifpoor2012_adapter.py
"""``torchcell.adapters.sharifpoor2012_adapter`` constructor tests on name-only datasets.

The four adapters add no node or edge builder of their own; what each adds is the conf
it loads (the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The checks
are ``_adapter_init_harness``'s: the exact conf rebuilt from the dataset's graph shape,
the wiring, and the refusal of a missing conf.
"""

from __future__ import annotations

import pytest

import torchcell.adapters.sharifpoor2012_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.sharifpoor2012_adapter import (
    DmiSharifpoor2012Adapter,
    SdlSharifpoor2012Adapter,
    SdlSpotAssaySharifpoor2012Adapter,
    SynthRescueSharifpoor2012Adapter,
)
from torchcell.datasets.scerevisiae.sharifpoor2012 import (
    DmiSharifpoor2012Dataset,
    SdlSharifpoor2012Dataset,
    SdlSpotAssaySharifpoor2012Dataset,
)
from torchcell.datasets.scerevisiae.sharifpoor2012_suppression import (
    SynthRescueSharifpoor2012Dataset,
)

_INIT_CASES = [
    AdapterCase(
        SdlSharifpoor2012Adapter,
        "sdl_sharifpoor2012_adapter.yaml",
        Shape("gene interaction phenotype"),
        SdlSharifpoor2012Dataset,
    ),
    AdapterCase(
        SdlSpotAssaySharifpoor2012Adapter,
        "sdl_spot_assay_sharifpoor2012_adapter.yaml",
        Shape("gene interaction phenotype"),
        SdlSpotAssaySharifpoor2012Dataset,
    ),
    AdapterCase(
        DmiSharifpoor2012Adapter,
        "dmi_sharifpoor2012_adapter.yaml",
        Shape("gene interaction phenotype"),
        DmiSharifpoor2012Dataset,
    ),
    AdapterCase(
        SynthRescueSharifpoor2012Adapter,
        "synth_rescue_sharifpoor2012_adapter.yaml",
        Shape("synthetic rescue phenotype", env_perturbation=True),
        SynthRescueSharifpoor2012Dataset,
    ),
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf each constructor loads is exactly the one its dataset's shape needs.

    The three Table S3, S4 and S7 stores are ``gene interaction phenotype`` with a
    plain genotype whose two perturbations are each served as a node, and no
    environment perturbation; the Table S9 store is ``synthetic rescue phenotype`` with
    the same genotype shape and one environment perturbation (the drug). Each
    adapter is checked against the dataset ``dataset_adapter_map`` pairs it with, the
    conf order is the registration order, no edge dangles, every chunked entity node is
    linked and the phenotype method matches the dataset's ``experiment_class``.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
