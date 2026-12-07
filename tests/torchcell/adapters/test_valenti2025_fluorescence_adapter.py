# tests/torchcell/adapters/test_valenti2025_fluorescence_adapter.py
# [[tests.torchcell.adapters.test_valenti2025_fluorescence_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_valenti2025_fluorescence_adapter.py
"""``torchcell.adapters.valenti2025_fluorescence_adapter`` constructor, and the node
the new ``protein fluorescence phenotype`` class projects.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness.expected_conf``: a
gene-keyed genotype with its perturbation nodes, the inducer as an environment
perturbation node, and the protein fluorescence phenotype with its reference.

The phenotype node tests use the loader's own phenotype builders, so the projected
properties are those of a real Valenti 2025 record (strain YAL001C in the 30 min
after-induction session) and of that session's non-fluorescent control.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import yaml

import torchcell.adapters.valenti2025_fluorescence_adapter as _init_module
import torchcell.datasets.scerevisiae.valenti2025 as loader
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.valenti2025_fluorescence_adapter import (
    ProteinFluorescenceValenti2025Adapter,
)
from torchcell.datasets.scerevisiae.valenti2025 import (
    ProteinFluorescenceValenti2025Dataset,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
SCHEMA = yaml.safe_load(
    (REPO_ROOT / "biocypher/config/torchcell_schema_config.yaml").read_text(
        encoding="utf-8"
    )
)
#: The 30 min after-induction session read as the mean intensity per cell.
SESSION = loader.FLUORESCENCE_SESSIONS[1]

_INIT_CASES = [
    AdapterCase(
        ProteinFluorescenceValenti2025Adapter,
        "protein_fluorescence_valenti2025_adapter.yaml",
        Shape("protein fluorescence phenotype", env_perturbation=True),
        ProteinFluorescenceValenti2025Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs: the
    protein fluorescence phenotype and its reference, perturbation nodes for the fusion
    and the integrated OsTIR1, the inducer as an environment perturbation, and
    ``memory_reduction_factor`` 1.0 on every chunked method, checked against the
    dataset ``dataset_adapter_map`` pairs the adapter with.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)


def _sha(model: Any) -> str:
    return hashlib.sha256(json.dumps(model.model_dump()).encode("utf-8")).hexdigest()


def _adapter() -> CellAdapter:
    return CellAdapter.__new__(CellAdapter)


def test_protein_fluorescence_node_projects_the_released_triplet_as_scalars() -> None:
    phenotype = loader.fluorescence_phenotype(
        SESSION, tagged_protein="YAL001C", value=412.5, sd=30.0, n=36
    )
    handler = cast(Any, CellAdapter._protein_fluorescence_phenotype_node).__wrapped__
    node = handler(
        _adapter(),
        {"experiment": SimpleNamespace(phenotype=phenotype)},
        "protein fluorescence phenotype (chunked)",
    )
    pid = _sha(phenotype)
    assert (node.get_id(), node.get_label(), node.get_preferred_id()) == (
        pid,
        "protein fluorescence phenotype",
        f"phenotype_{pid}",
    )
    assert node.get_properties() == {
        "graph_level": "node",
        "label_name": "protein_fluorescence",
        "label_statistic_name": "protein_fluorescence_se",
        "protein_fluorescence": 412.5,
        # the SD over 36 cells: 30 / sqrt(36)
        "protein_fluorescence_se": pytest.approx(5.0),
        "protein_fluorescence_uncertainty": 30.0,
        "protein_fluorescence_uncertainty_type": "sample_sd",
        "n_samples": 36,
        "sample_unit": "cell",
        "quantity": "mean_intensity_per_cell",
        "tagged_protein": "YAL001C",
        "reporter_gene": "eGFP",
        "readout": "microscopy_fluorescence",
        "signal_units": loader.signal_units(SESSION),
        "replicate_id": None,
        "fold_change": None,
        "fold_change_scale": None,
        "fold_change_reference_basis": None,
        "id": pid,
        "preferred_id": f"phenotype_{pid}",
    }


def test_reference_nodes_are_the_untagged_control_once_per_distinct_phenotype() -> None:
    """Two reference groups of one session share a control node; another session's
    control is a second node. The control states no spread, so those project as None.
    """
    short = loader.autofluorescence_phenotype(SESSION)
    long = loader.autofluorescence_phenotype(loader.FLUORESCENCE_SESSIONS[-1])
    adapter = _adapter()
    adapter.dataset = cast(
        Any,
        SimpleNamespace(
            experiment_reference_index=[
                SimpleNamespace(reference=SimpleNamespace(phenotype_reference=p))
                for p in (short, short, long)
            ]
        ),
    )
    nodes = adapter._get_protein_fluorescence_phenotype_reference_nodes()
    assert [node.get_id() for node in nodes] == [_sha(short), _sha(long)]
    assert {node.get_label() for node in nodes} == {"protein fluorescence phenotype"}
    props = nodes[0].get_properties()
    assert props["protein_fluorescence"] == SESSION.autofluorescence == 137.0
    assert props["tagged_protein"] is None
    absent = (
        "protein_fluorescence_se",
        "protein_fluorescence_uncertainty",
        "protein_fluorescence_uncertainty_type",
        "n_samples",
        "sample_unit",
    )
    assert [props[k] for k in absent] == [None] * len(absent)
    assert props["preferred_id"] == "protein fluorescence phenotype"


def test_graph_class_declares_exactly_the_projected_properties() -> None:
    """The yaml class and the node builder name the same properties, and the class is
    a ``phenotype member of`` source directly after its biosensor sibling.
    """
    phenotype = loader.fluorescence_phenotype(
        SESSION, tagged_protein="YAL001C", value=412.5, sd=30.0, n=36
    )
    declared = SCHEMA["protein fluorescence phenotype"]
    assert declared["is_a"] == "phenotypic feature"
    assert declared["represented_as"] == "node"
    projected = CellAdapter._protein_fluorescence_properties(phenotype)
    assert list(declared["properties"]) == list(projected)
    sources = SCHEMA["phenotype member of"]["source"]
    index = sources.index("protein fluorescence phenotype")
    assert sources[index - 1] == "biosensor fluorescence phenotype"
