# tests/torchcell/adapters/test_rossi2021_adapter.py
# [[tests.torchcell.adapters.test_rossi2021_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_rossi2021_adapter.py
"""``torchcell.adapters.rossi2021_adapter`` constructor tests on a name-only fake dataset.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness.expected_conf``: a
protein-DNA binding phenotype, perturbation nodes (a tagged sample carries the released
target as one perturbation) and no environment perturbation (the heat shock is the
culture treatment, stated on the environment itself).
"""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
from typing import Any, cast

import pytest

import torchcell.adapters.rossi2021_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.rossi2021_adapter import ProteinDnaBindingRossi2021Adapter
from torchcell.datamodels.schema import (
    BindingPeak,
    ProteinDnaBindingAssay,
    ProteinDnaBindingPhenotype,
)
from torchcell.datasets.scerevisiae.rossi2021 import ProteinDnaBindingRossi2021Dataset

_INIT_CASES = [
    AdapterCase(
        ProteinDnaBindingRossi2021Adapter,
        "protein_dna_binding_rossi2021_adapter.yaml",
        Shape("protein dna binding phenotype"),
        ProteinDnaBindingRossi2021Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    ``conf/protein_dna_binding_rossi2021_adapter.yaml``: 15 node and 13 edge methods
    (``protein dna binding phenotype``; plain genotype WITH perturbation nodes,
    since the released target name on the tag is what a query joins on; no
    environment perturbation; memory_reduction_factor 1.0 on every chunked method),
    checked against the dataset ``dataset_adapter_map`` pairs it with.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)


# --------------------------------------------------------------------------- #
# The CellAdapter's protein-DNA binding phenotype node and reference collector
# --------------------------------------------------------------------------- #
def _binding(**kw: Any) -> ProteinDnaBindingPhenotype:
    fields: dict[str, Any] = {
        "target": "Reb1",
        "assay": ProteinDnaBindingAssay.chip_exo,
        "antibody": "TAP-tag: Sigma i5006",
        "peak_caller": "ChExMix version: 0.3",
        "genome_build": "sacCer3",
        "peaks": [
            BindingPeak(chromosome="chrXII", start=490245, end=490246, score=1000),
            BindingPeak(chromosome="chrI", start=10, end=11, score=66),
        ],
        "sample_id": "101",
        "sample_accession": "GSM1",
        "replicate_id": "rep1",
    }
    fields.update(kw)
    return ProteinDnaBindingPhenotype(**fields)


def _id(phenotype: ProteinDnaBindingPhenotype) -> str:
    return hashlib.sha256(
        json.dumps(phenotype.model_dump()).encode("utf-8")
    ).hexdigest()


def test_the_binding_node_projects_the_locations_as_json_in_release_order() -> None:
    """The BED rows are one JSON string, in release order; the labels stay typed."""
    phenotype = _binding()
    handler = cast(Any, CellAdapter._protein_dna_binding_phenotype_node).__wrapped__
    node = handler(
        CellAdapter.__new__(CellAdapter),
        {"experiment": SimpleNamespace(phenotype=phenotype)},
        "protein dna binding phenotype (chunked)",
    )
    pid = _id(phenotype)
    assert (node.get_id(), node.get_label(), node.get_preferred_id()) == (
        pid,
        "protein dna binding phenotype",
        f"phenotype_{pid}",
    )
    assert node.get_properties() == {
        "graph_level": "global",
        "label_name": "peaks",
        "label_statistic_name": None,
        "target": "Reb1",
        "assay": "chip_exo",
        "antibody": "TAP-tag: Sigma i5006",
        "peak_caller": "ChExMix version: 0.3",
        "genome_build": "sacCer3",
        "peaks": (
            '[{"chromosome": "chrXII", "start": 490245, "end": 490246, "score": 1000}, '
            '{"chromosome": "chrI", "start": 10, "end": 11, "score": 66}]'
        ),
        "sample_id": "101",
        "sample_accession": "GSM1",
        "replicate_id": "rep1",
        "id": pid,
        "preferred_id": f"phenotype_{pid}",
    }


def test_binding_reference_nodes_are_the_empty_controls_deduplicated() -> None:
    """Three references, two equal: two nodes, each with no location and no sample."""
    control: dict[str, Any] = {
        "peaks": [],
        "sample_id": None,
        "sample_accession": None,
        "replicate_id": None,
    }
    first = _binding(**control)
    second = _binding(
        target="H3K4me3",
        assay=ProteinDnaBindingAssay.mnase_chip_seq,
        antibody="Abcam ab8580",
        **control,
    )
    adapter = CellAdapter.__new__(CellAdapter)
    adapter.dataset = cast(
        Any,
        SimpleNamespace(
            experiment_reference_index=[
                SimpleNamespace(reference=SimpleNamespace(phenotype_reference=p))
                for p in (first, first, second)
            ]
        ),
    )
    nodes = adapter._get_protein_dna_binding_phenotype_reference_nodes()
    assert [(n.get_id(), n.get_label()) for n in nodes] == [
        (_id(first), "protein dna binding phenotype"),
        (_id(second), "protein dna binding phenotype"),
    ]
    props = nodes[1].get_properties()
    assert (
        props["target"],
        props["assay"],
        props["peaks"],
        props["sample_accession"],
        props["preferred_id"],
    ) == ("H3K4me3", "mnase_chip_seq", "[]", None, "protein dna binding phenotype")
