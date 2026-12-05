# tests/torchcell/adapters/test_newman2006_noise_adapter.py
# [[tests.torchcell.adapters.test_newman2006_noise_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_newman2006_noise_adapter.py
"""``torchcell.adapters.newman2006_noise_adapter``: the conf it loads and the noise node.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness.expected_conf``: a
protein-noise phenotype, a GFP-fusion perturbation per genotype, and no environment
perturbation.

``ProteinNoisePhenotype`` is a new graph class, so its two ``CellAdapter`` methods are
pinned here too: the chunked node, the deduplicated reference node (whose coefficient
of variation is an empty mapping beside a typed gap), and the property set against
the BioCypher schema yaml.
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
import torchcell.adapters.newman2006_noise_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.newman2006_noise_adapter import ProteinNoiseNewman2006Adapter
from torchcell.datamodels import schema as s
from torchcell.datasets.scerevisiae.newman2006 import (
    NOISE_MEASUREMENT_TYPE,
    ProteinNoiseNewman2006Dataset,
    _reference_cv_gap,
)

REPO_ROOT = Path(torchcell.__file__).resolve().parent.parent
NODE_BOOKKEEPING = {"id", "preferred_id"}

CASE = AdapterCase(
    ProteinNoiseNewman2006Adapter,
    "protein_noise_newman2006_adapter.yaml",
    Shape("protein noise phenotype"),
    ProteinNoiseNewman2006Dataset,
)


def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``conf/protein_noise_newman2006_adapter.yaml``: 15 node and 13 edge methods.

    The phenotype method matches the dataset's ``experiment_class``, the perturbation
    node and its genotype edge are enabled, no environment perturbation method is, and
    memory_reduction_factor is 1.0 on every chunked method. The adapter keeps the
    dataset and the worker / chunk sizes it was given, calls ``wandb.init`` once and
    logs the method table; nothing is printed.
    """
    assert_construction(CASE, monkeypatch, capsys)


def test_init_refuses_a_missing_conf_before_wandb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(CASE, _init_module, monkeypatch)


def test_a_conf_that_is_not_a_mapping_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A conf whose top level is a list raises ``TypeError`` naming the path."""
    monkeypatch.setattr(yaml, "safe_load", lambda file: ["not", "a map"])
    with pytest.raises(
        TypeError, match="protein_noise_newman2006_adapter.yaml is not a mapping$"
    ):
        ProteinNoiseNewman2006Adapter(
            dataset=None,  # type: ignore[arg-type]
            process_workers=1,
            io_workers=1,
        )


# ------------------------------------------------------- the protein noise node
def _sha(model: Any) -> str:
    return hashlib.sha256(json.dumps(model.model_dump()).encode("utf-8")).hexdigest()


def _noise(**kw: Any) -> s.ProteinNoisePhenotype:
    """Table S1 row YAL005C in YEPD: CV 25.1 percent, DM 13.0966."""
    fields: dict[str, Any] = {
        "protein_noise_cv": {"YAL005C": 25.1},
        "cv_scale": s.CoefficientOfVariationScale.percent,
        "cv_distance_to_median": {"YAL005C": 13.096602760306945},
        "n_replicates": {"YAL005C": 2},
        "measurement_type": NOISE_MEASUREMENT_TYPE,
    }
    return s.ProteinNoisePhenotype(**(fields | kw))


def _reference(orf: str) -> s.ProteinNoisePhenotype:
    """The reference the loader writes: no CV, the typed gap naming the protein."""
    return s.ProteinNoisePhenotype(
        protein_noise_cv={},
        cv_scale=s.CoefficientOfVariationScale.percent,
        n_replicates={},
        measurement_type=NOISE_MEASUREMENT_TYPE,
        provenance_gaps=[_reference_cv_gap(orf)],
    )


def _chunked(phenotype: s.ProteinNoisePhenotype) -> Any:
    """The node of one record, through the handler behind ``@data_chunker``."""
    handler = cast(Any, CellAdapter._protein_noise_phenotype_node).__wrapped__
    return handler(
        CellAdapter.__new__(CellAdapter),
        {"experiment": SimpleNamespace(phenotype=phenotype)},
        "protein noise phenotype (chunked)",
    )


def test_protein_noise_phenotype_node_projects_every_field() -> None:
    """Each protein-keyed dict is one JSON string; the scale is its value."""
    phenotype = _noise(protein_noise_cv_se={"YAL005C": 0.5})
    node = _chunked(phenotype)
    pid = _sha(phenotype)
    assert (node.get_id(), node.get_label(), node.get_preferred_id()) == (
        pid,
        "protein noise phenotype",
        f"phenotype_{pid}",
    )
    assert node.get_properties() == {
        "graph_level": "node",
        "label_name": "protein_noise_cv",
        "label_statistic_name": "protein_noise_cv_se",
        "protein_noise_cv": '{"YAL005C": 25.1}',
        "cv_scale": "percent",
        "protein_noise_cv_se": '{"YAL005C": 0.5}',
        "cv_distance_to_median": '{"YAL005C": 13.096602760306945}',
        "n_replicates": '{"YAL005C": 2}',
        "measurement_type": "gfp_fusion_flow_cytometry_fsc_ssc_gated_cv",
        "replicate_id": None,
        "id": pid,
        "preferred_id": f"phenotype_{pid}",
    }


def test_protein_noise_optional_maps_project_as_none() -> None:
    """A record with no SE and no distance serves null columns, not ``"null"``."""
    properties = _chunked(_noise(cv_distance_to_median=None)).get_properties()
    assert properties["protein_noise_cv_se"] is None
    assert properties["cv_distance_to_median"] is None


def test_protein_noise_node_properties_are_the_declared_class_properties() -> None:
    """The node carries exactly the properties the BioCypher schema yaml declares."""
    config = yaml.safe_load(
        (REPO_ROOT / "biocypher/config/torchcell_schema_config.yaml").read_text(
            encoding="utf-8"
        )
    )
    declared = set(config["protein noise phenotype"]["properties"])
    assert set(_chunked(_noise()).get_properties()) - NODE_BOOKKEEPING == declared


def test_protein_noise_reference_nodes_are_deduplicated_and_keep_the_empty_map() -> (
    None
):
    """Three references, two equal: two nodes, each with ``"{}"`` for the gapped CV."""
    phenotypes = [_reference("YAL005C"), _reference("YAL005C"), _reference("YBR118W")]
    adapter = CellAdapter.__new__(CellAdapter)
    adapter.dataset = cast(
        Any,
        SimpleNamespace(
            experiment_reference_index=[
                SimpleNamespace(
                    reference=SimpleNamespace(
                        phenotype_reference=p, model_dump=lambda i=i: {"r": i}
                    )
                )
                for i, p in enumerate(phenotypes)
            ]
        ),
    )
    nodes = adapter._get_protein_noise_phenotype_reference_nodes()
    label = "protein noise phenotype"
    assert [n.get_label() for n in nodes] == [label, label]
    assert [n.get_preferred_id() for n in nodes] == [label, label]
    assert [n.get_id() for n in nodes] == [_sha(phenotypes[0]), _sha(phenotypes[2])]
    assert [n.get_properties()["protein_noise_cv"] for n in nodes] == ["{}", "{}"]
    assert [n.get_properties()["n_replicates"] for n in nodes] == ["{}", "{}"]
    edges = adapter._get_phenotype_to_experiment_reference_edges()
    assert {e.get_source_id() for e in edges} == {n.get_id() for n in nodes}
