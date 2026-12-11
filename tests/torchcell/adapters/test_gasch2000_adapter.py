# tests/torchcell/adapters/test_gasch2000_adapter.py
# [[tests.torchcell.adapters.test_gasch2000_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_gasch2000_adapter.py
"""``torchcell.adapters.gasch2000_adapter`` constructor tests on a name-only fake dataset.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness.expected_conf``: the
ratio-only microarray phenotype, perturbation nodes (the yap1 and msn2 msn4 deletions
and the MSN2 and MSN4 plasmid copies on DBY7286), and the stresses as environment
perturbations.
"""

from __future__ import annotations

import pytest

import torchcell.adapters.gasch2000_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.gasch2000_adapter import MicroarrayRatioGasch2000Adapter
from torchcell.datasets.scerevisiae.gasch2000 import MicroarrayRatioGasch2000Dataset

_INIT_CASES = [
    AdapterCase(
        MicroarrayRatioGasch2000Adapter,
        "microarray_ratio_gasch2000_adapter.yaml",
        Shape(
            "microarray expression ratio phenotype",
            perturbation=True,
            env_perturbation=True,
        ),
        MicroarrayRatioGasch2000Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    ``MicroarrayRatioGasch2000Adapter`` loads
    ``conf/microarray_ratio_gasch2000_adapter.yaml``: 17 node and 15 edge methods
    (``microarray expression ratio phenotype``; a plain genotype with perturbation
    nodes; environment perturbations; memory_reduction_factor 1.0 on every chunked
    method), checked against the dataset ``dataset_adapter_map`` pairs it with.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)


def test_the_verification_entry_dispatches_to_the_loader_verify_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ratio-family runner entry names the store and calls the loader's verifier."""
    from torchcell.datasets.scerevisiae import gasch2000
    from torchcell.verification import runners
    from torchcell.verification.report import Provenance, VerificationReport

    seen: list[tuple[str, str]] = []
    sentinel = VerificationReport(
        dataset_name=gasch2000.DATASET_NAME,
        provenance=Provenance(source_uri="synthetic"),
    )

    def fake(dataset_root: str, data_root: str) -> VerificationReport:
        seen.append((dataset_root, data_root))
        return sentinel

    monkeypatch.setattr(gasch2000, "verify_build", fake)
    spec = runners.EXPRESSION_RATIO_DATASETS[gasch2000.DATASET_NAME]
    assert spec["root"] == gasch2000.DATASET_ROOT
    assert spec["expected_count"] == gasch2000.N_STORED == 165
    assert spec["provenance"].citation_key == gasch2000.CITATION_KEY
    assert spec["verify"]("/store", "/root") is sentinel
    assert seen == [("/store", "/root")]
