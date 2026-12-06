# tests/torchcell/adapters/test_grossbach2022_adapter
# [[tests.torchcell.adapters.test_grossbach2022_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_grossbach2022_adapter.py
"""The three Grossbach 2022 phenotype node methods and the five adapters' confs.

Each leaf projects every field but ``provenance_gaps`` as a property named by the field
(a dict as a JSON string, an enum as its value); the experiment-side node id is the
sha256 of the phenotype's ``model_dump``; the reference side emits one node per
distinct reference. Each adapter loads its own ``conf/grossbach2022_<sheet>_adapter.yaml``:
a ``segregant genotype`` node, no perturbation or environment-perturbation methods, and
the sheet's phenotype pair.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, cast

import pytest

import torchcell.adapters.grossbach2022_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.grossbach2022_adapter import (
    PhosphoproteomeGrossbach2022Adapter,
    PhosphoResidualGrossbach2022Adapter,
    ProteinResidualGrossbach2022Adapter,
    ProteomeGrossbach2022Adapter,
    TranscriptomeGrossbach2022Adapter,
)
from torchcell.datamodels.schema import (
    MolecularLayer,
    MolecularTraitResidualPhenotype,
    Phosphopeptide,
    PhosphopeptideAbundancePhenotype,
    RNASeqLogExpressionPhenotype,
)
from torchcell.datasets.scerevisiae.grossbach2022 import (
    PhosphoproteomeGrossbach2022Dataset,
    PhosphoResidualGrossbach2022Dataset,
    ProteinResidualGrossbach2022Dataset,
    ProteomeGrossbach2022Dataset,
    TranscriptomeGrossbach2022Dataset,
)

_PEP = "FGSDDEEADAEAEK(1P)_1"


def _rnaseq() -> RNASeqLogExpressionPhenotype:
    return RNASeqLogExpressionPhenotype(
        expression_log2={"YAL001C": 9.5, "YAL002W": 1.25},
        measurement_type="rnaseq_star_deseq2_rlog_combat_gene_length_log2",
        replicate_id="LG3",
    )


def _phospho() -> PhosphopeptideAbundancePhenotype:
    return PhosphopeptideAbundancePhenotype(
        phosphopeptide_abundance={_PEP: 13.0},
        phosphopeptides={_PEP: Phosphopeptide.from_trait(_PEP, "YAL003W")},
        measurement_type="tio2_swath_ms_openswath_mapdia_combat",
        replicate_id="LG3",
    )


def _residual() -> MolecularTraitResidualPhenotype:
    return MolecularTraitResidualPhenotype(
        residual={"YAL001C": -0.5},
        trait_protein={"YAL001C": "YAL001C"},
        response_layer=MolecularLayer.protein_abundance,
        predictor_layer=MolecularLayer.transcript_abundance,
        regression="robust linear regression",
        replicate_id=None,
    )


def test_rnaseq_log_expression_properties_project_every_field() -> None:
    assert CellAdapter._rnaseq_log_expression_properties(_rnaseq()) == {
        "graph_level": "node",
        "label_name": "expression_log2",
        "label_statistic_name": None,
        "expression_log2": '{"YAL001C": 9.5, "YAL002W": 1.25}',
        "measurement_type": "rnaseq_star_deseq2_rlog_combat_gene_length_log2",
        "replicate_id": "LG3",
    }


def test_phosphopeptide_abundance_properties_project_every_field() -> None:
    props = CellAdapter._phosphopeptide_abundance_properties(_phospho())
    assert props == {
        "graph_level": "node",
        "label_name": "phosphopeptide_abundance",
        "label_statistic_name": None,
        "phosphopeptide_abundance": '{"' + _PEP + '": 13.0}',
        "phosphopeptides": json.dumps(
            {
                _PEP: {
                    "sequence": "FGSDDEEADAEAEK",
                    "n_phosphogroups": 1,
                    "trait_index": 1,
                    "protein": "YAL003W",
                }
            }
        ),
        "measurement_type": "tio2_swath_ms_openswath_mapdia_combat",
        "replicate_id": "LG3",
    }


def test_molecular_trait_residual_properties_project_every_field() -> None:
    assert CellAdapter._molecular_trait_residual_properties(_residual()) == {
        "graph_level": "node",
        "label_name": "residual",
        "label_statistic_name": None,
        "residual": '{"YAL001C": -0.5}',
        "trait_protein": '{"YAL001C": "YAL001C"}',
        "response_layer": "protein_abundance",
        "predictor_layer": "transcript_abundance",
        "regression": "robust linear regression",
        "replicate_id": None,
    }


_NODE_CASES = [
    (
        "_rnaseq_log_expression_phenotype_node",
        "_get_rnaseq_log_expression_phenotype_reference_nodes",
        "rnaseq log expression phenotype",
        _rnaseq,
    ),
    (
        "_phosphopeptide_abundance_phenotype_node",
        "_get_phosphopeptide_abundance_phenotype_reference_nodes",
        "phosphopeptide abundance phenotype",
        _phospho,
    ),
    (
        "_molecular_trait_residual_phenotype_node",
        "_get_molecular_trait_residual_phenotype_reference_nodes",
        "molecular trait residual phenotype",
        _residual,
    ),
]


@pytest.mark.parametrize(("node", "reference", "label", "make"), _NODE_CASES)
def test_phenotype_nodes_are_content_addressed_and_references_deduplicated(
    node: str, reference: str, label: str, make: Any
) -> None:
    """The experiment node id is the content hash; two equal references are one node."""
    phenotype = make()

    class _Experiment:
        pass

    experiment = _Experiment()
    experiment.phenotype = phenotype  # type: ignore[attr-defined]
    adapter = CellAdapter.__new__(CellAdapter)
    undecorated = cast(Any, getattr(CellAdapter, node)).__wrapped__
    emitted = undecorated(adapter, {"experiment": experiment}, f"{label} (chunked)")
    digest = hashlib.sha256(
        json.dumps(phenotype.model_dump()).encode("utf-8")
    ).hexdigest()
    assert emitted.get_id() == digest
    assert emitted.get_label() == label
    assert emitted.get_properties()["label_name"] == phenotype.label_name

    class _Reference:
        phenotype_reference = phenotype

    class _Entry:
        reference = _Reference()

    adapter.dataset = type(
        "D", (), {"experiment_reference_index": [_Entry(), _Entry()]}
    )()
    nodes = getattr(adapter, reference)()
    assert [(n.get_id(), n.get_label()) for n in nodes] == [(digest, label)]


_INIT_CASES = [
    AdapterCase(
        TranscriptomeGrossbach2022Adapter,
        "grossbach2022_transcriptome_adapter.yaml",
        Shape("rnaseq log expression phenotype", perturbation=False),
        TranscriptomeGrossbach2022Dataset,
    ),
    AdapterCase(
        ProteomeGrossbach2022Adapter,
        "grossbach2022_proteome_adapter.yaml",
        Shape("protein abundance phenotype", perturbation=False),
        ProteomeGrossbach2022Dataset,
    ),
    AdapterCase(
        PhosphoproteomeGrossbach2022Adapter,
        "grossbach2022_phosphoproteome_adapter.yaml",
        Shape("phosphopeptide abundance phenotype", perturbation=False),
        PhosphoproteomeGrossbach2022Dataset,
    ),
    AdapterCase(
        ProteinResidualGrossbach2022Adapter,
        "grossbach2022_protein_residual_adapter.yaml",
        Shape("molecular trait residual phenotype", perturbation=False),
        ProteinResidualGrossbach2022Dataset,
    ),
    AdapterCase(
        PhosphoResidualGrossbach2022Adapter,
        "grossbach2022_phospho_residual_adapter.yaml",
        Shape("molecular trait residual phenotype", perturbation=False),
        PhosphoResidualGrossbach2022Dataset,
    ),
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Each adapter loads its own conf: segregant genotype nodes, NO perturbation and NO
    environment-perturbation nodes, the sheet's phenotype pair, memory_reduction_factor
    1.0 on every chunked method; the map pairs it with exactly its dataset class.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
