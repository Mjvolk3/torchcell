# tests/torchcell/adapters/test_boer2010_adapter.py
# [[tests.torchcell.adapters.test_boer2010_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_boer2010_adapter.py
"""``torchcell.adapters.boer2010_adapter`` constructor tests on a name-only fake dataset.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The dataset is
``SimpleNamespace(name="FakeDataset")``; ``wandb`` and ``datetime`` in ``cell_adapter``
are replaced by the recorder and the pinned clock of ``_sga_adapter_harness``. The
expected conf is rebuilt from the dataset's graph shape by
``_adapter_init_harness.expected_conf``.
"""

from __future__ import annotations

import pytest

import torchcell.adapters.boer2010_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.boer2010_adapter import MetabolomeBoer2010Adapter
from torchcell.datasets.scerevisiae.boer2010 import MetabolomeBoer2010Dataset

_INIT_CASES = [
    AdapterCase(
        MetabolomeBoer2010Adapter,
        "metabolome_boer2010_adapter.yaml",
        Shape("metabolite phenotype", env_perturbation=True),
        MetabolomeBoer2010Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    ``MetabolomeBoer2010Adapter`` loads ``conf/metabolome_boer2010_adapter.yaml``: 17
    node and 15 edge methods (``metabolite phenotype``; plain genotype; perturbation
    nodes for the two auxotroph strains; the environment perturbation pair for the
    pH 5.0 physical perturbation; memory_reduction_factor 1.0 on every chunked method).

    The adapter is checked against the dataset ``dataset_adapter_map`` pairs it with
    (asserted to be the class above). The conf lists its methods in the order the
    adapter runs them, no edge dangles, every chunked entity node is linked, and the
    phenotype method matches that dataset's ``experiment_class``. The adapter keeps the
    dataset and the worker / chunk sizes it was given (3, 2, 500, 50), calls
    ``wandb.init`` once and logs the method table then the dataset name and the pinned
    start time; nothing is printed.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
