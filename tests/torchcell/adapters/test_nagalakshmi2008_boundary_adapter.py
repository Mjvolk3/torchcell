# tests/torchcell/adapters/test_nagalakshmi2008_boundary_adapter.py
# [[tests.torchcell.adapters.test_nagalakshmi2008_boundary_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_nagalakshmi2008_boundary_adapter.py
"""``torchcell.adapters.nagalakshmi2008_boundary_adapter``: the conf it loads and
the node class it enables.

The adapter class adds no builder of its own; what it adds is the conf it loads (the
knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness``: the dataset's own
phenotype class, no perturbation nodes (the one genotype is the unperturbed BY4741)
and no environment perturbation (one medium at one temperature). The ``transcript
boundary phenotype`` node class is new with this dataset, so its properties are pinned
here on a hand-built call set and on the reference's typed gap.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest

import torchcell.adapters.nagalakshmi2008_boundary_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.nagalakshmi2008_boundary_adapter import (
    TranscriptBoundaryNagalakshmi2008Adapter,
)
from torchcell.datamodels.schema import TranscriptBoundaryCall
from torchcell.datasets.scerevisiae import nagalakshmi2008 as n

BOUNDARY_LABEL = "transcript boundary phenotype"
CASE = AdapterCase(
    TranscriptBoundaryNagalakshmi2008Adapter,
    "transcript_boundary_nagalakshmi2008_adapter.yaml",
    Shape(BOUNDARY_LABEL, perturbation=False),
    n.TranscriptBoundaryNagalakshmi2008Dataset,
)


def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The conf is exactly the one the dataset's shape needs: 14 node and 12 edge
    methods, the dataset's own phenotype class, no perturbation and no environment
    perturbation, memory_reduction_factor 1.0 on every chunked method.
    """
    assert_construction(CASE, monkeypatch, capsys)


def test_init_refuses_a_missing_conf_before_wandb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(CASE, _init_module, monkeypatch)


def _content_id(phenotype: Any) -> str:
    return hashlib.sha256(
        json.dumps(phenotype.model_dump()).encode("utf-8")
    ).hexdigest()


class _Experiment:
    def __init__(self, phenotype: Any) -> None:
        self.phenotype = phenotype


class _Reference:
    def __init__(self, phenotype: Any) -> None:
        self.phenotype_reference = phenotype


class _Indexed:
    def __init__(self, phenotype: Any) -> None:
        self.reference = _Reference(phenotype)


class _Dataset:
    def __init__(self, phenotypes: list[Any]) -> None:
        self.experiment_reference_index = [_Indexed(p) for p in phenotypes]


def _bare_adapter(phenotypes: list[Any]) -> Any:
    adapter: Any = CellAdapter.__new__(CellAdapter)
    adapter.dataset = _Dataset(phenotypes)
    return adapter


# --------------------------------------------------------------------------- #
# transcript boundary phenotype
# --------------------------------------------------------------------------- #
def _calls() -> list[TranscriptBoundaryCall]:
    """A plus-strand call with both ends, a flagged 5' end and a 3'-only call."""
    return [
        TranscriptBoundaryCall(
            gene="YAL003W",
            chromosome="chr01",
            start=142176,
            end=143162,
            strand="+",
            five_prime_end=142100,
            three_prime_end=143300,
            five_prime_utr_length=76,
            three_prime_utr_length=138,
        ),
        TranscriptBoundaryCall(
            gene="YAL001C",
            chromosome="chr01",
            start=147596,
            end=151168,
            strand="-",
            five_prime_end=151100,
            five_prime_utr_flag="Potential_AUG_annotation_error",
        ),
        TranscriptBoundaryCall(
            gene="YAL002W",
            chromosome="chr01",
            start=143709,
            end=147533,
            strand="+",
            three_prime_end=147600,
            three_prime_utr_length=67,
        ),
    ]


BOUNDARIES = n.boundary_phenotype(_calls())
BUILD_JSON = n.released_genome_build().model_dump_json()


def test_boundary_properties_carry_the_calls_as_rows_in_release_order() -> None:
    """Every call is one row of ten columns, an unprinted value ``null`` in place."""
    properties = CellAdapter._transcript_boundary_properties(BOUNDARIES)
    assert properties == {
        "graph_level": "global",
        "label_name": "boundaries",
        "label_statistic_name": None,
        "genome_build": BUILD_JSON,
        "boundaries": (
            '[["YAL003W", "chr01", 142176, 143162, "+", 142100, 143300, 76, 138, '
            'null], ["YAL001C", "chr01", 147596, 151168, "-", 151100, null, null, '
            'null, "Potential_AUG_annotation_error"], ["YAL002W", "chr01", 143709, '
            '147533, "+", null, 147600, null, 67, null]]'
        ),
        "call_ref": n.table_s4_ref().model_dump_json(),
    }
    assert json.loads(properties["call_ref"]) == {
        "tier": "raw",
        "key": "nagalakshmiTranscriptionalLandscapeYeast2008",
        "path": "si/si2.zip",
        "member": "TableS4.xls",
        "sha256": "3f4fbe1db9fdf88997183a710e0d9023f47826c22dc4bb0811027ad131437260",
        "bytes": 478137,
        "media_type": "application/zip",
    }
    assert json.loads(properties["genome_build"])["name"] == (
        "SGD reference yeast genome assembly, downloaded January 2008"
    )


def test_boundary_reference_properties_state_no_calls() -> None:
    """The reference map does not exist: no call string and no table."""
    reference = n.reference_boundary_phenotype()
    assert CellAdapter._transcript_boundary_properties(reference) == {
        "graph_level": "global",
        "label_name": "boundaries",
        "label_statistic_name": None,
        "genome_build": BUILD_JSON,
        "boundaries": None,
        "call_ref": None,
    }


def test_boundary_node_is_content_addressed_by_the_whole_call_set() -> None:
    """The chunked handler's undecorated body, on the hand-built call set."""
    handler: Any = CellAdapter._transcript_boundary_phenotype_node
    node = handler.__wrapped__(
        _bare_adapter([]), {"experiment": _Experiment(BOUNDARIES)}, "unused"
    )
    content_id = _content_id(BOUNDARIES)
    assert node.get_id() == content_id
    assert node.get_preferred_id() == f"phenotype_{content_id}"
    assert node.get_label() == BOUNDARY_LABEL
    assert node.get_properties()["call_ref"] == n.table_s4_ref().model_dump_json()


def test_boundary_reference_collector_emits_one_node_per_distinct_reference() -> None:
    """The gapped reference repeated gives ONE node; the call set is a second."""
    reference = n.reference_boundary_phenotype()
    adapter = _bare_adapter([reference, BOUNDARIES, reference])
    nodes = adapter._get_transcript_boundary_phenotype_reference_nodes()
    assert [node.get_id() for node in nodes] == [
        _content_id(reference),
        _content_id(BOUNDARIES),
    ]
    assert [node.get_label() for node in nodes] == [BOUNDARY_LABEL, BOUNDARY_LABEL]
    assert [node.get_preferred_id() for node in nodes] == [
        BOUNDARY_LABEL,
        BOUNDARY_LABEL,
    ]
    assert [node.get_properties()["boundaries"] is None for node in nodes] == [
        True,
        False,
    ]
