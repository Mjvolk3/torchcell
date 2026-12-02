# tests/torchcell/adapters/test_aulakh2025_adapter.py
"""Aulakh 2025 adapters: each conf enables only methods CellAdapter has, and the
nodes these datasets depend on carry the properties they depend on.
"""

from __future__ import annotations

import inspect
import os.path as osp
import re
from typing import Any

import pytest
import yaml

import torchcell.adapters.aulakh2025_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.aulakh2025_adapter import (
    EnvMetalDepletionEffectAulakh2025Adapter,
    EnvMetalDepletionFitnessAulakh2025Adapter,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datamodels.media import SM_ALLELE_AULAKH2025
from torchcell.datasets.scerevisiae import aulakh2025 as a
from torchcell.datasets.scerevisiae.aulakh2025 import (
    EnvMetalDepletionEffectAulakh2025Dataset,
    EnvMetalDepletionFitnessAulakh2025Dataset,
)
from torchcell.knowledge_graphs.dataset_adapter_map import dataset_adapter_map

_CONF_DIR = osp.join(osp.dirname(inspect.getfile(CellAdapter)), "conf")
_METHOD_NAME_RE = re.compile(r'\(\s*"([^"]+)",\s*self\._', re.MULTILINE)
_SLUGS = (
    "env_metal_depletion_fitness_aulakh2025",
    "env_metal_depletion_effect_aulakh2025",
)
_SPEC = {spec.label: spec for spec in a._CONDITIONS}


def _available_method_names() -> set[str]:
    """Every method name ``CellAdapter.__init__`` registers in its two tables."""
    return set(_METHOD_NAME_RE.findall(inspect.getsource(CellAdapter.__init__)))


def _conf(slug: str) -> dict[str, Any]:
    with open(osp.join(_CONF_DIR, f"{slug}_adapter.yaml")) as handle:
        loaded: dict[str, Any] = yaml.safe_load(handle)["cell_adapter"]
    return loaded


@pytest.mark.parametrize("slug", _SLUGS)
def test_conf_enables_only_methods_the_cell_adapter_has(slug: str) -> None:
    conf = _conf(slug)
    nodes = [entry["method_name"] for entry in conf["node_methods"]]
    edges = [entry["method_name"] for entry in conf["edge_methods"]]
    missing = (set(nodes) | set(edges)) - _available_method_names()
    assert not missing, missing
    # gene-keyed genotype: a genotype node, a perturbation node and their edge
    assert "genotype (chunked)" in nodes and "perturbation (chunked)" in nodes
    assert "segregant genotype (chunked)" not in nodes
    assert "perturbation to genotype (chunked)" in edges
    for name in (
        "environment (chunked)",
        "media (chunked)",
        "temperature (chunked)",
        "environment perturbation (chunked)",
        "environment perturbation reference",
        "environment response phenotype (chunked)",
        "environment response phenotype reference",
    ):
        assert name in nodes, name
    for name in (
        "media to environment (chunked)",
        "temperature to environment (chunked)",
        "environment perturbation to environment (chunked)",
        "environment perturbation to environment reference",
        "phenotype to experiment (chunked)",
    ):
        assert name in edges, name


def test_the_two_confs_enable_the_same_methods() -> None:
    """One sheet, two columns: the graph shape of the two stores is identical."""
    fitness, effect = (_conf(slug) for slug in _SLUGS)
    assert fitness == effect


def test_the_build_pairs_each_dataset_with_its_own_adapter() -> None:
    assert (
        dataset_adapter_map[EnvMetalDepletionFitnessAulakh2025Dataset]
        is EnvMetalDepletionFitnessAulakh2025Adapter
    )
    assert (
        dataset_adapter_map[EnvMetalDepletionEffectAulakh2025Dataset]
        is EnvMetalDepletionEffectAulakh2025Adapter
    )
    assert EnvMetalDepletionFitnessAulakh2025Adapter.__mro__[1] is CellAdapter
    assert EnvMetalDepletionEffectAulakh2025Adapter.__mro__[1] is CellAdapter


def test_the_control_medium_is_the_library_node() -> None:
    """``AE`` hashes to the shared ``SM_ALLELE_AULAKH2025`` media node."""
    media = a.condition_environment(_SPEC["AE"]).media
    assert CellAdapter._media_node_id(media) == CellAdapter._media_node_id(
        SM_ALLELE_AULAKH2025
    )


def test_seventeen_conditions_serve_sixteen_media_nodes() -> None:
    """Media identity is by composition: Fe and Fe_DiP share the Fe-omission medium.

    The chelator arm differs by its environment perturbation, not by its medium, so
    the two labels are one media node and every other label is its own.
    """
    ids = {
        label: CellAdapter._media_node_id(a.condition_environment(spec).media)
        for label, spec in _SPEC.items()
    }
    assert len(ids) == 17
    assert ids["Fe"] == ids["Fe_DiP"]
    assert len(set(ids.values())) == 16


def test_only_the_chelator_arm_emits_an_environment_perturbation() -> None:
    with_perturbation = [
        label
        for label, spec in _SPEC.items()
        if a.condition_environment(spec).perturbations
    ]
    assert with_perturbation == ["Fe_DiP"]


def test_the_chelator_is_projected_on_the_perturbation_node() -> None:
    (perturbation,) = a.condition_environment(_SPEC["Fe_DiP"]).perturbations
    props = CellAdapter._environment_perturbation_node_from(
        perturbation
    ).get_properties()
    assert props["perturbation_type"] == "small_molecule"
    assert props["compound_name"] == "2,2'-bipyridine"
    assert props["inchikey"] == "ROFVEXUMMXZLPA-UHFFFAOYSA-N"
    assert props["concentration_value"] == 0.05
    assert props["concentration_unit"] == "mM"


# The constructor (exact conf content, wiring, refusal); the checks are in
# tests/torchcell/adapters/_adapter_init_harness.py.
_INIT_CASES = [
    AdapterCase(
        EnvMetalDepletionFitnessAulakh2025Adapter,
        "env_metal_depletion_fitness_aulakh2025_adapter.yaml",
        Shape("environment response phenotype", env_perturbation=True),
        EnvMetalDepletionFitnessAulakh2025Dataset,
    ),
    AdapterCase(
        EnvMetalDepletionEffectAulakh2025Adapter,
        "env_metal_depletion_effect_aulakh2025_adapter.yaml",
        Shape("environment response phenotype", env_perturbation=True),
        EnvMetalDepletionEffectAulakh2025Dataset,
    ),
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    Both adapters load a conf of 17 node and 15 edge methods (``environment response
    phenotype``; gene-keyed genotype; perturbation nodes; environment-perturbation
    nodes; memory_reduction_factor 1.0 on every chunked method). The two confs differ
    only in their header comment, so the content check cannot tell a constructor that
    loaded its sibling's conf; the missing-conf test below pins the file name.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
