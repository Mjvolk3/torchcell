# tests/torchcell/adapters/test_yu2021_amino_acid_adapter.py
# [[tests.torchcell.adapters.test_yu2021_amino_acid_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_yu2021_amino_acid_adapter.py
"""``torchcell.adapters.yu2021_amino_acid_adapter`` constructor tests on a name-only fake dataset.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness.expected_conf``:
a metabolite phenotype, no gene perturbation (every genotype is the unedited
CEN.PK113-7D strain) and no environment perturbation (the feed is the media and the
dilution rate an environment property).
"""

from __future__ import annotations

import pytest

import torchcell.adapters.yu2021_amino_acid_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.yu2021_amino_acid_adapter import AminoAcidYu2021Adapter
from torchcell.datasets.scerevisiae.yu2021 import AminoAcidYu2021Dataset

_INIT_CASES = [
    AdapterCase(
        AminoAcidYu2021Adapter,
        "amino_acid_yu2021_adapter.yaml",
        Shape("metabolite phenotype", perturbation=False),
        AminoAcidYu2021Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``conf/amino_acid_yu2021_adapter.yaml``: 14 node and 12 edge methods.

    The phenotype method matches the dataset's ``experiment_class``, no perturbation,
    perturbation->genotype or environment perturbation method is enabled, and
    memory_reduction_factor is 1.0 on every chunked method. The adapter keeps the
    dataset and the worker / chunk sizes it was given, calls ``wandb.init`` once and
    logs the method table; nothing is printed.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)


def test_a_conf_that_is_not_a_mapping_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A conf whose top level is a list is a ``TypeError`` naming the file.

    The check runs before the base adapter is initialized, so no dataset is read.
    """
    monkeypatch.setattr("yaml.safe_load", lambda _file: ["not", "a map"])
    with pytest.raises(
        TypeError, match=r"amino_acid_yu2021_adapter.yaml is not a mapping"
    ):
        AminoAcidYu2021Adapter(
            dataset=None,  # type: ignore[arg-type]
            process_workers=1,
            io_workers=1,
        )
