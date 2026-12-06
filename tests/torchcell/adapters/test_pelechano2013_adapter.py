# tests/torchcell/adapters/test_pelechano2013_adapter.py
# [[tests.torchcell.adapters.test_pelechano2013_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_pelechano2013_adapter.py
"""``torchcell.adapters.pelechano2013_adapter``: the conf the constructor loads, and the
``transcript isoform phenotype`` node ``CellAdapter`` writes for its records.

The adapter adds no node or edge builder of its own; it adds the conf (the
knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness.expected_conf``: a
transcript-isoform phenotype, no perturbation nodes (the strain is the unperturbed wild
type) and no environment perturbation (one medium per record).
"""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
from typing import Any, cast

import pytest

import torchcell.adapters.pelechano2013_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.pelechano2013_adapter import (
    TranscriptIsoformPelechano2013Adapter,
)
from torchcell.datamodels.schema import (
    CultureGrowthPhase,
    TranscriptIsoformCall,
    TranscriptIsoformPhenotype,
    TranscriptIsoformSetKind,
)
from torchcell.datasets.scerevisiae import pelechano2013 as p
from torchcell.datasets.scerevisiae.pelechano2013 import (
    TranscriptIsoformPelechano2013Dataset,
)

_INIT_CASES = [
    AdapterCase(
        TranscriptIsoformPelechano2013Adapter,
        "transcript_isoform_pelechano2013_adapter.yaml",
        Shape("transcript isoform phenotype", perturbation=False),
        TranscriptIsoformPelechano2013Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    ``conf/transcript_isoform_pelechano2013_adapter.yaml``: 14 node and 12 edge methods
    (``transcript isoform phenotype``; a plain genotype with NO perturbation nodes,
    since the strain is the wild type; no environment perturbation;
    memory_reduction_factor 1.0 on every chunked method), checked against the dataset
    ``dataset_adapter_map`` pairs it with.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)


def _phenotype() -> TranscriptIsoformPhenotype:
    """Two released rows of Supplementary Data 1 in YPD, one of them unnamed."""
    return TranscriptIsoformPhenotype(
        isoform_set_kind=TranscriptIsoformSetKind.unique,
        genome_build="SGD R64",
        isoforms=[
            TranscriptIsoformCall(
                chromosome="1",
                strand="-",
                five_prime_end=101170,
                three_prime_end=100022,
                read_count=28,
                annotation_class="Covering one intact ORF",
                annotated_feature="YAL025C",
            ),
            TranscriptIsoformCall(
                chromosome="1",
                strand="-",
                five_prime_end=100652,
                three_prime_end=100038,
                read_count=0,
                annotation_class="Overlap 3' of one ORF",
                annotated_feature=None,
            ),
        ],
        n_samples=2,
        n_libraries=8,
        growth_phase=CultureGrowthPhase.exponential,
    )


def _id(phenotype: TranscriptIsoformPhenotype) -> str:
    return hashlib.sha256(
        json.dumps(phenotype.model_dump()).encode("utf-8")
    ).hexdigest()


def test_the_isoform_node_lays_the_calls_out_by_column() -> None:
    """One JSON object of equal-length lists in release order; the scalars stay typed.

    A printed 0 stays 0 and an empty feature name stays ``null``.
    """
    phenotype = _phenotype()
    handler = cast(Any, CellAdapter._transcript_isoform_phenotype_node).__wrapped__
    node = handler(
        CellAdapter.__new__(CellAdapter),
        {"experiment": SimpleNamespace(phenotype=phenotype)},
        "transcript isoform phenotype (chunked)",
    )
    pid = _id(phenotype)
    assert (node.get_id(), node.get_label(), node.get_preferred_id()) == (
        pid,
        "transcript isoform phenotype",
        f"phenotype_{pid}",
    )
    properties = dict(node.get_properties())
    assert (properties.pop("id"), properties.pop("preferred_id")) == (
        pid,
        f"phenotype_{pid}",
    )
    assert json.loads(properties.pop("isoforms")) == {
        "chromosome": ["1", "1"],
        "strand": ["-", "-"],
        "five_prime_end": [101170, 100652],
        "three_prime_end": [100022, 100038],
        "read_count": [28, 0],
        "annotation_class": ["Covering one intact ORF", "Overlap 3' of one ORF"],
        "annotated_feature": ["YAL025C", None],
    }
    assert properties == {
        "graph_level": "global",
        "label_name": "isoforms",
        "label_statistic_name": None,
        "isoform_set_kind": "unique",
        "genome_build": "SGD R64",
        "n_samples": 2,
        "n_libraries": 8,
        "growth_phase": "exponential",
    }
    assert CellAdapter.TRANSCRIPT_ISOFORM_COLUMNS == tuple(
        TranscriptIsoformCall.model_fields
    )


def test_the_reference_nodes_are_one_per_list_kind_with_gapped_isoforms() -> None:
    """Four records share two references (unique, major), each the JSON ``null``."""
    references = [
        p.reference_phenotype(table.isoform_set_kind) for table, _ in p.RECORD_PLAN
    ]
    adapter = CellAdapter.__new__(CellAdapter)
    adapter.dataset = cast(
        Any,
        SimpleNamespace(
            experiment_reference_index=[
                SimpleNamespace(reference=SimpleNamespace(phenotype_reference=ref))
                for ref in references
            ]
        ),
    )
    nodes = adapter._get_transcript_isoform_phenotype_reference_nodes()
    assert [node.get_id() for node in nodes] == [_id(references[0]), _id(references[2])]
    assert {node.get_label() for node in nodes} == {"transcript isoform phenotype"}
    assert [
        (
            node.get_properties()["isoform_set_kind"],
            node.get_properties()["isoforms"],
            node.get_properties()["n_samples"],
            node.get_properties()["growth_phase"],
        )
        for node in nodes
    ] == [("unique", "null", None, None), ("major", "null", None, None)]
