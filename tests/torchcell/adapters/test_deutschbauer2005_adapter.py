# tests/torchcell/adapters/test_deutschbauer2005_adapter.py
"""The two Deutschbauer 2005 adapter confs enable exactly the methods the dataset's
records need, and a strain-level and a tag-level record go through the existing node
builders.

A method name in a conf that is not in ``CellAdapter``'s tables fails SILENTLY at KG
build time (the method is simply never called), so the enable-lists are checked against
the tables rather than eyeballed.
"""

from __future__ import annotations

import json
import os.path as osp
import re
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

import torchcell.adapters as adapters_package
import torchcell.adapters.deutschbauer2005_adapter as _init_module
import torchcell.datasets.scerevisiae.deutschbauer2005 as m
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
    install_recorder,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.deutschbauer2005_adapter import (
    FitnessDeutschbauer2005Adapter,
    TagFitnessDeutschbauer2005Adapter,
)
from torchcell.data.data import ExperimentReferenceIndex
from torchcell.datamodels.schema import (
    StrainEnvironmentResponseExperiment,
    StrainEnvironmentResponseExperimentReference,
    StrainReferenceGenome,
)
from torchcell.datasets.scerevisiae.deutschbauer2005 import (
    FitnessDeutschbauer2005Dataset,
    TagFitnessDeutschbauer2005Dataset,
)

CONFS = (
    "fitness_deutschbauer2005_adapter.yaml",
    "tag_fitness_deutschbauer2005_adapter.yaml",
)


def _load(name: str) -> dict[str, Any]:
    path = osp.join(osp.dirname(adapters_package.__file__), "conf", name)
    with open(path) as handle:
        loaded: dict[str, Any] = yaml.safe_load(handle)
    return loaded


def _methods(name: str) -> tuple[set[str], set[str]]:
    conf = _load(name)["cell_adapter"]
    return (
        {entry["method_name"] for entry in conf["node_methods"]},
        {entry["method_name"] for entry in conf["edge_methods"]},
    )


def test_every_enabled_method_exists_in_the_cell_adapter_tables() -> None:
    """A conf naming a method the adapter does not implement is a silent no-op."""
    import torchcell.adapters.cell_adapter as module

    with open(module.__file__) as handle:
        source = handle.read()
    for name in CONFS:
        conf = _load(name)["cell_adapter"]
        assert len(conf["node_methods"]) == 15 and len(conf["edge_methods"]) == 13
        for entry in conf["node_methods"] + conf["edge_methods"]:
            assert f'"{entry["method_name"]}"' in source, entry["method_name"]


def test_the_confs_serve_gene_keyed_genotypes_and_no_environment_perturbation() -> None:
    """The pool cultures carry no perturbation object; the deletions are gene-keyed."""
    for name in CONFS:
        nodes, edges = _methods(name)
        assert "genotype (chunked)" in nodes
        assert "perturbation (chunked)" in nodes
        assert "perturbation to genotype (chunked)" in edges
        assert "segregant genotype (chunked)" not in nodes
        assert "media (chunked)" in nodes
        assert "environment response phenotype (chunked)" in nodes
        assert "environment response phenotype reference" in nodes
        assert "environment perturbation (chunked)" not in nodes
        assert "environment perturbation to environment (chunked)" not in edges
        assert "crispr construct (chunked)" not in nodes


def test_the_two_adapters_are_distinct_classes_over_one_enable_list() -> None:
    assert (
        FitnessDeutschbauer2005Adapter.__name__
        != TagFitnessDeutschbauer2005Adapter.__name__
    )
    assert issubclass(FitnessDeutschbauer2005Adapter, CellAdapter)
    assert issubclass(TagFitnessDeutschbauer2005Adapter, CellAdapter)
    assert _load(CONFS[0])["cell_adapter"] == _load(CONFS[1])["cell_adapter"]


# --------------------------------------------------------------------------- #
# A strain-level and a tag-level record through the existing node builders
# --------------------------------------------------------------------------- #
_ORF_CELLS = (
    "YAL002W\tVPS8\tprocess\tfunction\tcomponent\tno\t0.953\t0.928\t0.941\tno\t"
    "0.976\t0.991\t0.983\tno\t1.013\tno\t0.837\tYES"
)
_TAG_CELLS = (
    "83_13\tYAL002W\tVPS8\tuptag\tantisense\tno\t0.942\t1.175e-08\tND\tND\t"
    "ND\tND\tND\tND\tND\tND\tND\tND"
)


def _records(
    dataset_name: str, header: tuple[str, ...], cells: str, screens: Any, units: str
) -> list[tuple[StrainEnvironmentResponseExperiment, str]]:
    row = dict(zip(header, cells.split("\t"), strict=True))
    return list(
        m.iter_records(dataset_name, [row], screens, units, m.deutschbauer_background())
    )


def _adapter(reference: StrainEnvironmentResponseExperimentReference) -> Any:
    adapter: Any = CellAdapter.__new__(CellAdapter)
    adapter.dataset = SimpleNamespace(
        experiment_reference_index=[
            ExperimentReferenceIndex(reference=reference, member_indices=[0])
        ]
    )
    return adapter


def _node(adapter: Any, method: str, name: str, experiment: Any) -> list[Any]:
    built: list[Any] = getattr(CellAdapter, method).__wrapped__(
        adapter, {"experiment": experiment}, name
    )
    return built


def test_a_strain_record_emits_genome_reference_perturbation_and_phenotype_nodes() -> (
    None
):
    name = "FitnessDeutschbauer2005Dataset"
    records = _records(name, m.ORF_HEADER, _ORF_CELLS, m.STRAIN_SCREENS, m.STRAIN_UNITS)
    assert [column for _, column in records] == [s.column for s in m.STRAIN_SCREENS]
    by_column = {column: experiment for experiment, column in records}
    spec = next(s for s in m.STRAIN_SCREENS if s.column == "HET_AV")
    reference = m.build_reference(
        name, spec, m.STRAIN_UNITS, m.deutschbauer_background()
    )
    adapter = _adapter(reference)

    (genome,) = adapter._get_genome_nodes()
    assert genome.get_label() == "genome"
    assert genome.get_properties()["strain"] == "BY4743"
    back = StrainReferenceGenome.model_validate_json(
        genome.get_properties()["serialized_data"]
    )
    assert back.ploidy == "diploid"
    (ref_node,) = adapter._get_experiment_reference_nodes()
    assert ref_node.get_label() == "experiment reference"
    restored = StrainEnvironmentResponseExperimentReference.model_validate_json(
        ref_node.get_properties()["serialized_data"]
    )
    assert restored == reference
    assert restored.phenotype_reference.environment_response == 1.0

    het = by_column["HET_AV"]
    assert isinstance(het, StrainEnvironmentResponseExperiment)
    experiment_nodes = _node(adapter, "_experiment_node", "experiment (chunked)", het)
    assert experiment_nodes[0].get_label() == "experiment"
    (het_pert,) = _node(adapter, "_perturbation_node", "perturbation (chunked)", het)
    assert het_pert.get_label() == "perturbation"
    assert het_pert.get_properties()["perturbation_type"] == "heterozygous_deletion"
    assert het_pert.get_properties()["systematic_gene_name"] == "YAL002W"
    (hom_pert,) = _node(
        adapter, "_perturbation_node", "perturbation (chunked)", by_column["hom_mm_D"]
    )
    assert hom_pert.get_properties()["systematic_gene_name"] == "YAL002W"
    assert (
        hom_pert.get_properties()["perturbation_type"]
        != het_pert.get_properties()["perturbation_type"]
    )

    environment = _node(adapter, "_environment_node", "environment (chunked)", het)
    stored = json.loads(environment.get_properties()["serialized_data"])  # type: ignore[attr-defined]
    assert stored["perturbations"] == []
    assert stored["temperature"] is None
    assert stored["duration_generations"] == 20.0
    assert stored["pre_culture"]["source"] == "frozen_stock"

    phenotype = _node(
        adapter,
        "_environment_response_phenotype_node",
        "environment response phenotype (chunked)",
        het,
    )
    props = phenotype.get_properties()  # type: ignore[attr-defined]
    assert phenotype.get_label() == "environment response phenotype"  # type: ignore[attr-defined]
    assert props["environment_response"] == 0.941
    assert props["screen_id"] == "HET_AV"
    assert props["category_label"] == "no"
    assert props["measurement_type"] == "relative_growth_rate"


def test_a_tag_record_carries_its_tag_identity_and_probability() -> None:
    name = "TagFitnessDeutschbauer2005Dataset"
    ((experiment, column),) = _records(
        name, m.TAG_HEADER, _TAG_CELLS, m.TAG_SCREENS, m.TAG_UNITS
    )
    assert column == "ypd_HET_poolA_fit"
    spec = next(s for s in m.TAG_SCREENS if s.column == column)
    adapter = _adapter(
        m.build_reference(name, spec, m.TAG_UNITS, m.deutschbauer_background())
    )
    phenotype = _node(
        adapter,
        "_environment_response_phenotype_node",
        "environment response phenotype (chunked)",
        experiment,
    )
    props = phenotype.get_properties()  # type: ignore[attr-defined]
    assert props["environment_response"] == 0.942
    assert props["screen_id"] == "ypd_HET_poolA_fit"
    assert props["replicate_id"] == "83_13:uptag:antisense"
    assert experiment.phenotype.environment_response_p_value == 1.175e-08


# The constructor (exact conf content, wiring, refusal); the checks are in
# tests/torchcell/adapters/_adapter_init_harness.py.
_INIT_CASES = [
    AdapterCase(
        FitnessDeutschbauer2005Adapter,
        "fitness_deutschbauer2005_adapter.yaml",
        Shape("environment response phenotype"),
        FitnessDeutschbauer2005Dataset,
    ),
    AdapterCase(
        TagFitnessDeutschbauer2005Adapter,
        "tag_fitness_deutschbauer2005_adapter.yaml",
        Shape("environment response phenotype"),
        TagFitnessDeutschbauer2005Dataset,
    ),
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    Each adapter loads its own conf: 15 node and 13 edge methods (``environment
    response phenotype``; gene-keyed genotype; perturbation nodes; no
    environment-perturbation nodes; memory_reduction_factor 1.0 on every chunked
    method). The adapter is checked against the dataset ``dataset_adapter_map`` pairs
    it with, keeps the dataset and the worker / chunk sizes it was given, and calls
    ``wandb.init`` once.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)


def test_init_refuses_a_conf_that_is_not_a_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A conf parsing to a YAML list is refused by name before ``wandb.init``."""
    rec = install_recorder(monkeypatch)
    monkeypatch.setattr(yaml, "safe_load", lambda handle: ["a", "b"])
    message = (
        "fitness_deutschbauer2005_adapter.yaml must parse to a mapping, got "
        "<class 'omegaconf.listconfig.ListConfig'>"
    )
    dataset: Any = SimpleNamespace(name="x")
    with pytest.raises(TypeError, match=f"^{re.escape(message)}$"):
        FitnessDeutschbauer2005Adapter(dataset=dataset, process_workers=1, io_workers=1)
    assert rec.init_calls == 0
