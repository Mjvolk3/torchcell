# tests/torchcell/adapters/test_mcglincy2021_adapter.py
# [[tests.torchcell.adapters.test_mcglincy2021_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_mcglincy2021_adapter.py
"""``torchcell/adapters/mcglincy2021_adapter.py``: the conf it loads and the construct
node a multi-target guide shares.

McGlincy 2021 genome-scale CRISPRi guide fitness: 35,246 records,
EnvironmentResponseExperiment. A record carries one, two or three perturbations (one per
target gene the release names for the guide), each a CrisprInterferencePerturbation or,
for a non-ORF feature name, a ReleasedIdentifierPerturbation with
released_kind=crispr_interference; both are served as `perturbation` and both carry the
guide's CrisprConstruct, so the crispr-construct pair is enabled. The environment carries
one SmallMoleculePerturbation (anhydrotetracycline), so the environment-perturbation
pair is enabled.

A method name in the conf that is not in ``CellAdapter``'s tables fails SILENTLY at KG
build time, so the enable-list is checked against the tables rather than eyeballed.
"""

from __future__ import annotations

import hashlib
import json
import os.path as osp

import pytest

import torchcell.adapters.mcglincy2021_adapter as adapter_module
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
from torchcell.adapters import CrispriGuideFitnessMcGlincy2021Adapter as ExportedAdapter
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.mcglincy2021_adapter import (
    CrispriGuideFitnessMcGlincy2021Adapter,
)
from torchcell.datamodels.schema import (
    CrisprInterferencePerturbation,
    ReleasedIdentifierPerturbation,
)
from torchcell.datasets.scerevisiae.mcglincy2021 import (
    EFFECTOR,
    LIBRARY_POOL,
    CrispriGuideFitnessMcGlincy2021Dataset,
    GuideRow,
    ReleasedTarget,
    build_genotype,
)
from torchcell.knowledge_graphs.dataset_adapter_map import dataset_adapter_map

CONF_NAME = "crispri_guide_fitness_mcglincy2021_adapter.yaml"
CONF = osp.join(osp.dirname(osp.abspath(adapter_module.__file__)), "conf", CONF_NAME)

CASE = AdapterCase(
    CrispriGuideFitnessMcGlincy2021Adapter,
    CONF_NAME,
    Shape("environment response phenotype", crispr=True, env_perturbation=True),
    CrispriGuideFitnessMcGlincy2021Dataset,
)


def _two_target_row() -> GuideRow:
    """A hand-written guide naming one systematic ORF and one non-ORF feature."""
    return GuideRow(
        guide_id="YAL001C_01",
        spacer="ACGTACGTACGTACGTACGT",
        oligo="ACGTACGTACGTACGTACGT",
        target_loc="chrI:1000-1019:+",
        targets=(
            ReleasedTarget(
                name="YAL001C",
                common_name="TFC3",
                offset=-50.0,
                start_type="TSS",
                annotated=True,
            ),
            ReleasedTarget(
                name="snR67",
                common_name=None,
                offset=-120.0,
                start_type="CDS",
                annotated=True,
            ),
        ),
        lfc_mean=-0.5,
        lfc_se=0.05,
        n_barcodes=3,
    )


def test_every_configured_method_exists_in_the_adapter_tables() -> None:
    node_names, edge_names = adapter_method_names()
    conf_nodes, conf_edges = conf_methods(CONF)
    assert set(conf_nodes) <= node_names, set(conf_nodes) - node_names
    assert set(conf_edges) <= edge_names, set(conf_edges) - edge_names


def test_the_conf_serves_the_crispr_construct_and_inducer_pairs() -> None:
    conf_nodes, conf_edges = conf_methods(CONF)
    assert "crispr construct (chunked)" in conf_nodes
    assert "crispr construct to perturbation (chunked)" in conf_edges
    assert "environment response phenotype (chunked)" in conf_nodes
    assert "environment perturbation (chunked)" in conf_nodes
    assert "environment perturbation to environment (chunked)" in conf_edges


def test_the_dataset_is_mapped_to_this_adapter_and_exported() -> None:
    assert (
        dataset_adapter_map[CrispriGuideFitnessMcGlincy2021Dataset]
        is CrispriGuideFitnessMcGlincy2021Adapter
    )
    assert ExportedAdapter is CrispriGuideFitnessMcGlincy2021Adapter


def test_a_multi_target_guide_shares_one_construct_across_both_leaf_kinds() -> None:
    """Both leaves expose ``crispr``, the attribute the construct methods read, and the
    one guide plasmid is ONE construct node under two distinct perturbation ids.
    """
    orf, feature = build_genotype(_two_target_row()).perturbations
    assert isinstance(orf, CrisprInterferencePerturbation)
    assert isinstance(feature, ReleasedIdentifierPerturbation)
    nodes = [
        CellAdapter._crispr_construct_node_from(getattr(leaf, "crispr"))
        for leaf in (orf, feature)
    ]
    assert nodes[0].get_id() == nodes[1].get_id()
    assert nodes[0].get_label() == "crispr construct"
    properties = nodes[0].get_properties()
    assert properties["effector"] == EFFECTOR == "dCas9-Mxi1"
    assert properties["guide_sequence"] == "ACGTACGTACGTACGTACGT"
    assert properties["n_guides"] == 1
    assert properties["library_pool"] == LIBRARY_POOL
    assert nodes[0].get_id() == (
        hashlib.sha256(json.dumps(orf.crispr.model_dump()).encode("utf-8")).hexdigest()
    )
    perturbation_ids = {
        hashlib.sha256(json.dumps(leaf.model_dump()).encode("utf-8")).hexdigest()
        for leaf in (orf, feature)
    }
    assert len(perturbation_ids) == 2
    # the properties `_perturbation_node` reads exist on both leaves
    for leaf in (orf, feature):
        assert leaf.perturbation_type
        assert leaf.gene_namespace == "scerevisiae_s288c_sgd_systematic"
    assert (orf.systematic_gene_name, feature.systematic_gene_name) == (
        "YAL001C",
        "snR67",
    )


def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The constructor loads exactly the conf this dataset's shape needs: 18 node and
    16 edge methods (environment response phenotype, perturbation nodes, CRISPR
    construct nodes, environment-perturbation nodes).
    """
    assert_construction(CASE, monkeypatch, capsys)


def test_init_refuses_a_missing_conf_before_wandb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(CASE, adapter_module, monkeypatch)
