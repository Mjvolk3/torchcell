# tests/torchcell/adapters/test_chong2015_localization_adapter.py
# [[tests.torchcell.adapters.test_chong2015_localization_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_chong2015_localization_adapter.py
"""Chong 2015 ``localization_chong2015`` adapter: the constructor loads exactly the conf the store's
shape needs, and the
localization node carries the properties the store depends on.
"""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
from typing import Any, cast

import pytest

import torchcell.adapters.chong2015_localization_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.chong2015_localization_adapter import (
    LocalizationChong2015Adapter,
)
from torchcell.datamodels.schema import SubcellularLocalizationPhenotype
from torchcell.datasets.scerevisiae import chong2015 as c
from torchcell.datasets.scerevisiae.chong2015 import LocalizationChong2015Dataset
from torchcell.knowledge_graphs.dataset_adapter_map import dataset_adapter_map

_CASE = AdapterCase(
    LocalizationChong2015Adapter,
    "localization_chong2015_adapter.yaml",
    Shape("subcellular localization phenotype", env_perturbation=True),
    LocalizationChong2015Dataset,
)


def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The conf is 17 node and 15 edge methods: a gene-keyed genotype with its
    perturbation nodes, environment-perturbation nodes for the drug screens, and the
    ``subcellular localization phenotype`` class.
    """
    assert_construction(_CASE, monkeypatch, capsys)


def test_init_refuses_a_missing_conf_before_wandb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(_CASE, _init_module, monkeypatch)


def test_the_build_pairs_the_dataset_with_this_adapter() -> None:
    assert (
        dataset_adapter_map[LocalizationChong2015Dataset]
        is LocalizationChong2015Adapter
    )
    assert LocalizationChong2015Adapter.__mro__[1] is CellAdapter


def _localization(**changes: Any) -> SubcellularLocalizationPhenotype:
    scores = changes.pop("scores", {"Nucleus": 0.75, "Cytoplasm": 0.0})
    return c.localization_phenotype("YAL001C", scores, changes.pop("label", "WT1"))


def _id(phenotype: SubcellularLocalizationPhenotype) -> str:
    return hashlib.sha256(
        json.dumps(phenotype.model_dump()).encode("utf-8")
    ).hexdigest()


def test_the_localization_node_projects_the_scores_as_json() -> None:
    """The class-to-score map is one JSON string; protein and score type stay typed."""
    phenotype = _localization()
    handler = cast(Any, CellAdapter._subcellular_localization_phenotype_node)
    node = handler.__wrapped__(
        CellAdapter.__new__(CellAdapter),
        {"experiment": SimpleNamespace(phenotype=phenotype)},
        "subcellular localization phenotype (chunked)",
    )
    pid = _id(phenotype)
    assert (node.get_id(), node.get_label(), node.get_preferred_id()) == (
        pid,
        "subcellular localization phenotype",
        f"phenotype_{pid}",
    )
    assert node.get_properties() == {
        "graph_level": "node",
        "label_name": "localization_score",
        "label_statistic_name": None,
        "protein": "YAL001C",
        "localization_score": '{"Nucleus": 0.75, "Cytoplasm": 0.0}',
        "score_type": "fraction_of_cells_assigned_to_class",
        "n_cells": None,
        "replicate_id": "WT1",
        "id": pid,
        "preferred_id": f"phenotype_{pid}",
    }


def test_localization_reference_nodes_are_deduplicated() -> None:
    """Three references, two equal: two nodes, in first-seen order."""
    first = _localization()
    second = _localization(scores={"Vacuole/Vacuolar Membrane": 1.0}, label="RAP60")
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
    nodes = adapter._get_subcellular_localization_phenotype_reference_nodes()
    assert [(n.get_id(), n.get_label()) for n in nodes] == [
        (_id(first), "subcellular localization phenotype"),
        (_id(second), "subcellular localization phenotype"),
    ]
    props = nodes[1].get_properties()
    assert (props["replicate_id"], props["preferred_id"]) == (
        "RAP60",
        "subcellular localization phenotype",
    )
    assert json.loads(props["localization_score"]) == {"Vacuole/Vacuolar Membrane": 1.0}
