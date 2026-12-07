# tests/torchcell/adapters/test_goldstein2025_adapter.py
# [[tests.torchcell.adapters.test_goldstein2025_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_goldstein2025_adapter.py
"""The Goldstein 2025 adapter constructor and its conf.

The record shape is Hale 2024's (``SegregantPerturbationExperiment``), so the node and
edge methods are the ones ``test_hale2024_adapter`` exercises; what is new here is the
adapter class and its conf, which must enable exactly the methods the Hale 2024 conf
enables.
"""

from __future__ import annotations

import os.path as osp

import pytest
import yaml

import torchcell.adapters.goldstein2025_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.goldstein2025_adapter import (
    CrispriSegregantGoldstein2025Adapter,
)
from torchcell.datasets.scerevisiae.goldstein2025 import (
    CrispriSegregantGoldstein2025Dataset,
)

_CONF = "crispri_segregant_goldstein2025_adapter.yaml"
_INIT_CASES = [
    AdapterCase(
        CrispriSegregantGoldstein2025Adapter,
        _CONF,
        Shape("environment response phenotype", crispr=True, env_perturbation=True),
        CrispriSegregantGoldstein2025Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``conf/crispri_segregant_goldstein2025_adapter.yaml``: 19 node and 17 edge methods.

    The perturbed segregant genotype and its background node, ``perturbation`` and
    ``crispr construct``, environment perturbations, the environment response phenotype;
    edges add ``segregant background to genotype`` beside the CRISPRi pair. Everything
    else is the harness's contract (see ``_adapter_init_harness``).
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_raises_file_not_found_when_the_conf_is_absent(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert_missing_conf(case, _init_module, monkeypatch)


def test_the_conf_enables_exactly_the_hale2024_methods() -> None:
    conf_dir = osp.join(osp.dirname(_init_module.__file__), "conf")
    with open(osp.join(conf_dir, _CONF)) as fh:
        ours = yaml.safe_load(fh)
    with open(osp.join(conf_dir, "crispri_segregant_hale2024_adapter.yaml")) as fh:
        hale = yaml.safe_load(fh)
    assert ours == hale
    assert len(ours["cell_adapter"]["node_methods"]) == 19
    assert len(ours["cell_adapter"]["edge_methods"]) == 17
