# tests/torchcell/adapters/test_segregant_fitness_nguyenba2022_adapter.py
"""The Nguyen Ba 2022 adapter's conf, and its pooled fitness on the graph."""

from __future__ import annotations

import pytest

import torchcell.adapters.segregant_fitness_nguyenba2022_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.segregant_fitness_nguyenba2022_adapter import (
    SegregantFitnessNguyenBa2022Adapter,
)
from torchcell.datasets.scerevisiae.nguyenba2022 import (
    N_SAMPLES,
    SegregantFitnessNguyenBa2022Dataset,
)


def test_pooled_fitness_projects_its_value_and_standard_error() -> None:
    """The released fitness and its standard error reach the phenotype node."""
    phenotype = SegregantFitnessNguyenBa2022Dataset.phenotype_for(-0.0125, 0.0031)
    props = CellAdapter._environment_response_properties(phenotype)
    assert props["environment_response"] == -0.0125
    assert props["environment_response_se"] == 0.0031
    assert props["measurement_type"] == "relative_fitness"
    assert props["assay_type"] == "pooled_competitive_growth_barcode"
    assert props["label_name"] == "environment_response"
    assert phenotype.n_samples == N_SAMPLES == 2


_INIT_CASES = [
    AdapterCase(
        SegregantFitnessNguyenBa2022Adapter,
        "segregant_fitness_nguyenba2022_adapter.yaml",
        Shape(
            "environment response phenotype", perturbation=False, env_perturbation=True
        ),
        SegregantFitnessNguyenBa2022Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The constructor loads ``conf/segregant_fitness_nguyenba2022_adapter.yaml``:
    segregant genotype nodes, NO perturbation nodes, environment-perturbation nodes,
    the ``environment response phenotype`` pair, memory_reduction_factor 1.0 on every
    chunked method, and the dataset ``dataset_adapter_map`` pairs it with.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
