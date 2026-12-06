# tests/torchcell/adapters/test_guo2018_adapter.py
"""The three Guo 2018 adapter confs enable only methods the CellAdapter has, each conf
matches the shape of its dataset's records, and the released log2 fold change with its
p-value reaches the graph.
"""

from __future__ import annotations

import os.path as osp
from typing import Any, cast

import pytest

import torchcell.adapters.guo2018_adapter as _init_module
import torchcell.adapters.guo2018_adapter as adapter_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from tests.torchcell.adapters._crispr_adapter_conf import (
    adapter_method_names,
    conf_methods,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.guo2018_adapter import (
    CrisprOrfSmorfDeletionGuo2018Adapter,
    CrisprSgs1SubstitutionGuo2018Adapter,
    CrisprSgs1TilingGuo2018Adapter,
)
from torchcell.datamodels.schema import (
    AssayType,
    EnvironmentResponsePhenotype,
    MeasurementType,
    SampleUnit,
)
from torchcell.datasets.scerevisiae import guo2018 as g
from torchcell.datasets.scerevisiae.guo2018 import (
    CrisprOrfSmorfDeletionGuo2018Dataset,
    CrisprSgs1SubstitutionGuo2018Dataset,
    CrisprSgs1TilingGuo2018Dataset,
)

CONF_DIR = osp.join(osp.dirname(osp.abspath(adapter_module.__file__)), "conf")
TILING_CONF = osp.join(CONF_DIR, "crispr_sgs1_tiling_guo2018_adapter.yaml")
SUBSTITUTION_CONF = osp.join(CONF_DIR, "crispr_sgs1_substitution_guo2018_adapter.yaml")
ORF_CONF = osp.join(CONF_DIR, "crispr_orf_smorf_guo2018_adapter.yaml")
CONFS = (TILING_CONF, SUBSTITUTION_CONF, ORF_CONF)


def test_every_configured_method_exists_in_the_adapter_tables() -> None:
    node_names, edge_names = adapter_method_names()
    for conf in CONFS:
        conf_nodes, conf_edges = conf_methods(conf)
        assert set(conf_nodes) <= node_names, set(conf_nodes) - node_names
        assert set(conf_edges) <= edge_names, set(conf_edges) - edge_names


def test_every_conf_serves_the_environment_perturbation_pair() -> None:
    """Hydroxyurea, fluconazole and the heat shift are typed environment edits."""
    for conf in CONFS:
        conf_nodes, conf_edges = conf_methods(conf)
        assert "environment perturbation (chunked)" in conf_nodes
        assert "environment perturbation reference" in conf_nodes
        assert "environment perturbation to environment (chunked)" in conf_edges
        assert "environment perturbation to environment reference" in conf_edges


def test_only_the_orf_conf_serves_the_crispr_construct_pair() -> None:
    """The SGS1 tables release an allele label, which carries no construct to serve."""
    orf_nodes, orf_edges = conf_methods(ORF_CONF)
    assert "crispr construct (chunked)" in orf_nodes
    assert "crispr construct to perturbation (chunked)" in orf_edges
    for conf in (TILING_CONF, SUBSTITUTION_CONF):
        nodes, edges = conf_methods(conf)
        assert "crispr construct (chunked)" not in nodes
        assert "crispr construct to perturbation (chunked)" not in edges
    assert conf_methods(TILING_CONF) == conf_methods(SUBSTITUTION_CONF)


def test_the_orf_perturbation_carries_the_spacer_and_the_donor() -> None:
    """The ORF/smORF leaf is where the released 235 nt contig reaches the graph."""
    contig = (
        g.AMPLICON_HEAD + "A" * g.GUIDE_LENGTH + g.SGTAIL + "C" * g.DONOR_LENGTH
    ) + g.AMPLICON_TAIL
    perturbation = g.orf_deletion("YHR099W", contig)
    assert perturbation.crispr is not None
    assert perturbation.crispr.guide_sequence == "A" * g.GUIDE_LENGTH
    assert perturbation.donor_sequence == "C" * g.DONOR_LENGTH
    node = CellAdapter._crispr_construct_node_from(perturbation.crispr)
    assert node.get_properties()["guide_sequence"] == "A" * g.GUIDE_LENGTH


def test_the_sgs1_allele_leaf_has_no_construct_for_the_conf_to_serve() -> None:
    perturbation = g.sgs1_allele("sgs1∆1_20")
    # The leaf's `crispr` field is reserved for the dead-Cas kinds and stays None here,
    # and it has no donor field at all, so there is no construct node to emit.
    assert perturbation.crispr is None
    assert "donor_sequence" not in type(perturbation).model_fields
    assert perturbation.systematic_gene_name == "SGS1"
    assert perturbation.strain_label == "sgs1∆1_20"


def test_the_released_log2_fold_change_and_p_value_project() -> None:
    phenotype = EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.log2_ratio,
        assay_type=AssayType.pooled_competitive_growth_barcode,
        environment_response=-1.75,
        environment_response_p_value=1.2e-6,
        n_samples=2,
        sample_unit=SampleUnit.biological_replicate,
        screen_id="HU screen",
        units=g._units(g.LIBRARY_ORF_SMORF, "HU screen", g.ORF_ALPHA),
        provenance_gaps=g._dispersion_gaps(),
    )
    props = cast(Any, CellAdapter)._environment_response_properties(phenotype)
    assert props["environment_response"] == -1.75
    assert props["environment_response_p_value"] == 1.2e-6
    assert props["measurement_type"] == "log2_ratio"
    assert props["assay_type"] == "pooled_competitive_growth_barcode"
    assert props["screen_id"] == "HU screen"
    # No dispersion is released, so no SE is derived for the graph to carry.
    assert props["environment_response_se"] is None


_INIT_CASES = [
    AdapterCase(
        CrisprSgs1TilingGuo2018Adapter,
        "crispr_sgs1_tiling_guo2018_adapter.yaml",
        Shape("environment response phenotype", env_perturbation=True),
        CrisprSgs1TilingGuo2018Dataset,
    ),
    AdapterCase(
        CrisprSgs1SubstitutionGuo2018Adapter,
        "crispr_sgs1_substitution_guo2018_adapter.yaml",
        Shape("environment response phenotype", env_perturbation=True),
        CrisprSgs1SubstitutionGuo2018Dataset,
    ),
    AdapterCase(
        CrisprOrfSmorfDeletionGuo2018Adapter,
        "crispr_orf_smorf_guo2018_adapter.yaml",
        Shape("environment response phenotype", crispr=True, env_perturbation=True),
        CrisprOrfSmorfDeletionGuo2018Dataset,
    ),
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf each constructor loads is exactly the one its dataset's shape needs.

    The two SGS1 adapters load the environment-response conf without the CRISPR
    construct pair (their genotype states a released allele label); the ORF/smORF
    adapter loads the same conf plus that pair. Each is checked against the dataset
    ``dataset_adapter_map`` pairs it with, no edge dangles, every chunked entity node is
    linked, and the phenotype method matches the dataset's ``experiment_class``.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
