# tests/torchcell/adapters/test_faure2022_adapter.py
# [[tests.torchcell.adapters.test_faure2022_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_faure2022_adapter.py
"""``torchcell.adapters.faure2022_adapter`` constructor tests on a name-only fake dataset.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness.expected_conf``: a
protein fragment complementation phenotype, the plasmid-borne domain variant as a
first-class perturbation node, and the environment-perturbation lane, since every
record is selected in methotrexate.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import yaml

import torchcell
import torchcell.adapters.faure2022_adapter as _init_module
import torchcell.datasets.scerevisiae.faure2022 as faure
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.faure2022_adapter import (
    ProteinFragmentComplementationFaure2022Adapter,
)
from torchcell.datamodels import schema as s
from torchcell.datasets.scerevisiae.faure2022 import (
    ProteinFragmentComplementationFaure2022Dataset,
)
from torchcell.knowledge_graphs.kg_manifest import SCHEMA_CONFIG_RELPATH

REPO_ROOT = Path(torchcell.__file__).resolve().parent.parent

_INIT_CASES = [
    AdapterCase(
        ProteinFragmentComplementationFaure2022Adapter,
        "protein_fragment_complementation_faure2022_adapter.yaml",
        Shape(
            "protein fragment complementation phenotype",
            perturbation=True,
            env_perturbation=True,
        ),
        ProteinFragmentComplementationFaure2022Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    ``ProteinFragmentComplementationFaure2022Adapter`` loads
    ``conf/protein_fragment_complementation_faure2022_adapter.yaml``: the protein
    fragment complementation phenotype and its reference, perturbation nodes carrying
    the released variant sequence, the methotrexate environment perturbation and its
    reference, and ``memory_reduction_factor`` 1.0 on every chunked method, checked
    against the dataset ``dataset_adapter_map`` pairs it with.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)


# --------------------------------------------------------------------------- #
# the phenotype node the conf enables (#1457)
# --------------------------------------------------------------------------- #
def _phenotype(pca_type: str = "Binding") -> s.ProteinFragmentComplementationPhenotype:
    library = faure.LIBRARIES[("GRB2-SH3", pca_type)]
    row = faure.Row(
        protein="GRB2-SH3",
        pca_type=pca_type,
        aa_seq="AYVQALFDFDPQ",
        nham_aa=1,
        is_wt=False,
        fitness=-1.5,
        sigma=0.08,
        growth_rate=0.2,
        growth_rate_sigma=0.03,
    )
    return faure.phenotype(row, library)


def _phenotype_id(phenotype: s.ProteinFragmentComplementationPhenotype) -> str:
    return hashlib.sha256(
        json.dumps(phenotype.model_dump()).encode("utf-8")
    ).hexdigest()


def test_the_phenotype_node_projects_every_field_as_a_scalar() -> None:
    """The node's properties are the graph class's, enums as values, gaps as None."""
    phenotype = _phenotype()
    adapter = CellAdapter.__new__(CellAdapter)
    handler = cast(
        Any, CellAdapter._protein_fragment_complementation_phenotype_node
    ).__wrapped__
    node = handler(
        adapter,
        {"experiment": SimpleNamespace(phenotype=phenotype)},
        "protein fragment complementation phenotype (chunked)",
    )
    pid = _phenotype_id(phenotype)
    assert (node.get_id(), node.get_label(), node.get_preferred_id()) == (
        pid,
        "protein fragment complementation phenotype",
        f"phenotype_{pid}",
    )
    props = {
        k: v
        for k, v in node.get_properties().items()
        if k not in {"id", "preferred_id"}
    }
    assert props == {
        "graph_level": "global",
        "label_name": "pca_score",
        "label_statistic_name": "pca_score_se",
        "assay": "binding_pca",
        "reporter_enzyme": "DHFR",
        "interactor_a": "GRB2-SH3",
        "interactor_b": "GAB2",
        "score_scale": "log_enrichment_relative_to_wild_type",
        "pca_score": -1.5,
        "pca_score_se": 0.08,
        "pca_score_uncertainty": 0.08,
        "pca_score_uncertainty_type": "standard_error",
        "growth_rate": 0.2,
        "growth_rate_uncertainty": 0.03,
        "growth_rate_uncertainty_type": "standard_error",
        "n_samples": None,
        "sample_unit": None,
        "variant_hamming_distance": 1,
        "score_units": faure.SCORE_UNITS,
        "growth_rate_units": "per hour",
        "input_count": None,
        "output_count": None,
        "count_unit": None,
        "library_id": None,
        "replicate_id": None,
    }
    schema = yaml.safe_load((REPO_ROOT / SCHEMA_CONFIG_RELPATH).read_text("utf-8"))
    declared = schema["protein fragment complementation phenotype"]["properties"]
    assert list(props) == list(declared)


def test_the_reference_nodes_are_one_per_distinct_reference_phenotype() -> None:
    """A reference repeated across records is one node; an untyped rate projects None."""
    binding = _phenotype()
    abundance = _phenotype("Abundance").model_copy(
        update={
            "growth_rate": None,
            "growth_rate_uncertainty": None,
            "growth_rate_uncertainty_type": None,
            "growth_rate_units": None,
        }
    )
    adapter = CellAdapter.__new__(CellAdapter)
    adapter.dataset = SimpleNamespace(
        experiment_reference_index=[
            SimpleNamespace(reference=SimpleNamespace(phenotype_reference=p))
            for p in (binding, binding, abundance)
        ]
    )
    nodes = adapter._get_protein_fragment_complementation_phenotype_reference_nodes()
    assert [n.get_id() for n in nodes] == [
        _phenotype_id(binding),
        _phenotype_id(abundance),
    ]
    assert {n.get_preferred_id() for n in nodes} == {
        "protein fragment complementation phenotype"
    }
    props = nodes[1].get_properties()
    assert (props["assay"], props["interactor_b"]) == ("abundance_pca", None)
    assert props["growth_rate_uncertainty_type"] is None
    assert props["growth_rate_units"] is None
