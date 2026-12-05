# tests/torchcell/adapters/test_mcmanus2014_adapter.py
# [[tests.torchcell.adapters.test_mcmanus2014_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_mcmanus2014_adapter.py
"""``torchcell.adapters.mcmanus2014_adapter``: the conf the constructor loads, on a
name-only fake dataset, and the ribosome-profiling node the conf enables.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness.expected_conf``: a
ribosome profiling translation phenotype, no perturbation nodes (every record is the
unperturbed reference strain) and no environment perturbation (one medium at one
temperature). The phenotype node's properties are checked on a schema-built phenotype,
since the ribosome-profiling leaf is new with this dataset (#1318).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

import torchcell.adapters.mcmanus2014_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.mcmanus2014_adapter import RibosomeProfilingMcManus2014Adapter
from torchcell.datamodels.schema import RibosomeProfilingTranslationPhenotype
from torchcell.datasets.scerevisiae.mcmanus2014 import (
    RibosomeProfilingMcManus2014Dataset,
)
from torchcell.verification.sourced import ProvenanceGap, ProvenanceGapReason

REPO_ROOT = Path(__file__).resolve().parents[3]
NODE_CLASS = "ribosome profiling translation phenotype"

_INIT_CASES = [
    AdapterCase(
        RibosomeProfilingMcManus2014Adapter,
        "ribosome_profiling_mcmanus2014_adapter.yaml",
        Shape(NODE_CLASS, perturbation=False),
        RibosomeProfilingMcManus2014Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    ``conf/ribosome_profiling_mcmanus2014_adapter.yaml``: 14 node and 12 edge methods
    (``ribosome profiling translation phenotype``; a plain genotype with no
    perturbation nodes; no environment perturbation; memory_reduction_factor 1.0 on
    every chunked method), checked against the dataset ``dataset_adapter_map`` pairs
    it with.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)


def _phenotype(**fields: Any) -> RibosomeProfilingTranslationPhenotype:
    base: dict[str, Any] = {
        "ribosome_footprint_count": {"YAL001C": 12, "YAL002W": 0},
        "mrna_count": {"YAL001C": 30, "YAL002W": 7},
        "measurement_type": (
            "ribosome_profiling_allele_specific_downsampled_orf_read_count"
        ),
        "replicate_id": "A",
    }
    return RibosomeProfilingTranslationPhenotype(**{**base, **fields})


def test_phenotype_properties_project_the_count_dicts_as_json() -> None:
    """Both read-count dicts are JSON strings keyed by the released gene identifier,
    a released 0 stays 0, and the property names are the graph class's, in its order.
    """
    properties = CellAdapter._ribosome_profiling_translation_properties(_phenotype())
    assert properties == {
        "graph_level": "node",
        "label_name": "ribosome_footprint_count",
        "label_statistic_name": None,
        "ribosome_footprint_count": '{"YAL001C": 12, "YAL002W": 0}',
        "mrna_count": '{"YAL001C": 30, "YAL002W": 7}',
        "measurement_type": (
            "ribosome_profiling_allele_specific_downsampled_orf_read_count"
        ),
        "replicate_id": "A",
    }
    assert json.loads(properties["mrna_count"]) == {"YAL001C": 30, "YAL002W": 7}
    schema = yaml.safe_load(
        (REPO_ROOT / "biocypher/config/torchcell_schema_config.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert list(schema[NODE_CLASS]["properties"]) == list(properties)
    assert NODE_CLASS in schema["phenotype member of"]["source"]


def test_phenotype_properties_keep_a_gapped_mrna_library_null() -> None:
    """A profile with no matched mRNA library projects ``mrna_count`` as null, not as
    the JSON string ``"null"`` and not as an empty dict.
    """
    gapped = _phenotype(
        mrna_count=None,
        replicate_id=None,
        provenance_gaps=[
            ProvenanceGap(
                field="mrna_count",
                reason=ProvenanceGapReason.not_released_by_primary,
                note="the release carries no matched mRNA library",
            )
        ],
    )
    properties = CellAdapter._ribosome_profiling_translation_properties(gapped)
    assert properties["mrna_count"] is None
    assert properties["replicate_id"] is None
    assert properties["ribosome_footprint_count"] == '{"YAL001C": 12, "YAL002W": 0}'
