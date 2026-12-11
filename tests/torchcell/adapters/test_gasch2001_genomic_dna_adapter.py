# tests/torchcell/adapters/test_gasch2001_genomic_dna_adapter.py
# [[tests.torchcell.adapters.test_gasch2001_genomic_dna_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_gasch2001_genomic_dna_adapter.py
"""``torchcell.adapters.gasch2001_genomic_dna_adapter`` constructor tests on a name-only
fake dataset, plus the node properties of the genomic DNA ratio graph class.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness.expected_conf``.
"""

from __future__ import annotations

import json

import pytest

import torchcell.adapters.gasch2001_genomic_dna_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.gasch2001_genomic_dna_adapter import (
    GenomicDnaRatioGasch2001Adapter,
)
from torchcell.datamodels import schema as s
from torchcell.datasets.scerevisiae import gasch2001
from torchcell.datasets.scerevisiae.gasch2001 import GenomicDnaRatioGasch2001Dataset

_INIT_CASES = [
    AdapterCase(
        GenomicDnaRatioGasch2001Adapter,
        "genomic_dna_ratio_gasch2001_adapter.yaml",
        Shape("microarray genomic dna ratio phenotype"),
        GenomicDnaRatioGasch2001Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    15 node and 13 edge methods: ``microarray genomic dna ratio phenotype`` and the
    perturbation nodes of the mec1 and dun1 strains; no environment perturbation.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)


def _counted_phenotype() -> s.MicroarrayGenomicDnaRatioPhenotype:
    return s.MicroarrayGenomicDnaRatioPhenotype(
        dna_log2_ratio={"YDR001C": 0.94, "YAL001C": -0.03},
        measurement_type="log2_red_green_ratio",
        reference_basis="wild-type genomic DNA",
        array_platform="ORF array",
        n_replicates={"YDR001C": 2, "YAL001C": 1},
    )


def test_genomic_dna_ratio_properties_serialize_the_maps_and_keep_a_gap_null() -> None:
    """The per-element maps are JSON strings in sorted key order; the rest stays typed."""
    gapped = gasch2001.genomic_dna_phenotype(
        {"YDR001C": 0.94, "YAL001C": -0.03}, "wt_genomic_dna"
    )
    props = CellAdapter._microarray_genomic_dna_ratio_properties(gapped)
    assert props == {
        "graph_level": "node",
        "label_name": "dna_log2_ratio",
        "label_statistic_name": None,
        "dna_log2_ratio": json.dumps({"YAL001C": -0.03, "YDR001C": 0.94}),
        "measurement_type": gasch2001.MEASUREMENT_TYPE,
        "reference_basis": gasch2001.REFERENCE_BASIS["wt_genomic_dna"],
        "array_platform": gasch2001.ARRAY_PLATFORM,
        "n_replicates": None,
    }
    counted = CellAdapter._microarray_genomic_dna_ratio_properties(_counted_phenotype())
    assert counted["n_replicates"] == json.dumps({"YAL001C": 1, "YDR001C": 2})
    assert counted["reference_basis"] == "wild-type genomic DNA"
