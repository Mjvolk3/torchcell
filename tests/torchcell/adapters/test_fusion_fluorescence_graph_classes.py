# tests/torchcell/adapters/test_fusion_fluorescence_graph_classes.py
# [[tests.torchcell.adapters.test_fusion_fluorescence_graph_classes]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_fusion_fluorescence_graph_classes.py
"""The two fusion-library phenotype node classes ``CellAdapter`` serves (#1468).

``gfp fluorescence abundance phenotype`` and ``protein localization phenotype`` are the
graph classes of ``GfpFluorescenceAbundancePhenotype`` and
``ProteinLocalizationPhenotype``. Each is checked three ways: the chunked node method
projects every field under its own name (the list-valued ``localization`` as one JSON
string), the reference method emits one node per distinct reference phenotype, and the
properties the adapter writes are exactly the ones the BioCypher schema declares.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import yaml

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datamodels import schema as s
from torchcell.verification.sourced import ProvenanceGap, ProvenanceGapReason

REPO_ROOT = Path(__file__).resolve().parents[3]
SCHEMA = yaml.safe_load(
    (REPO_ROOT / "biocypher/config/torchcell_schema_config.yaml").read_text(
        encoding="utf-8"
    )
)
# BioCypherNode adds these two to every node's properties.
NODE_BOOKKEEPING = {"id", "preferred_id"}
ABUNDANCE = "gfp fluorescence abundance phenotype"
LOCALIZATION = "protein localization phenotype"


def _sha(model: Any) -> str:
    return hashlib.sha256(json.dumps(model.model_dump()).encode("utf-8")).hexdigest()


def _gap(field: str) -> ProvenanceGap:
    return ProvenanceGap(
        field=field, reason=ProvenanceGapReason.not_reported_by_primary
    )


def _intensity(**kw: Any) -> s.GfpFluorescenceAbundancePhenotype:
    fields: dict[str, Any] = dict(
        fluorescence_intensity=227.7,
        fluorescence_intensity_uncertainty=91.69,
        fluorescence_intensity_uncertainty_type=s.UncertaintyType.sample_sd,
        sample_unit=s.SampleUnit.cell,
        tagged_protein="YDL126C",
        fluorophore="GFP",
        readout=s.ReporterReadout.microscopy_fluorescence,
        intensity_units="arbitrary units",
        replicate_id="Repeat 2",
        provenance_gaps=[_gap("n_samples"), _gap("fluorescence_intensity_se")],
    )
    fields.update(kw)
    return s.GfpFluorescenceAbundancePhenotype(**fields)


def _call(**kw: Any) -> s.ProteinLocalizationPhenotype:
    fields: dict[str, Any] = dict(
        localization=["nucleus", "cytosol"],
        tagged_protein="YPR188C",
        fluorophore="GFP",
        readout=s.ReporterReadout.microscopy_fluorescence,
        assignment_method="manual assignment from images",
    )
    fields.update(kw)
    return s.ProteinLocalizationPhenotype(**fields)


def _node(method: Any, phenotype: Any, label: str) -> Any:
    """The chunk handler behind ``@data_chunker``, called on one record."""
    record = {"experiment": SimpleNamespace(phenotype=phenotype)}
    return cast(Any, method).__wrapped__(
        CellAdapter.__new__(CellAdapter), record, f"{label} (chunked)"
    )


def test_abundance_node_projects_every_field_as_a_scalar() -> None:
    phenotype = _intensity()
    node = _node(
        CellAdapter._gfp_fluorescence_abundance_phenotype_node, phenotype, ABUNDANCE
    )
    pid = _sha(phenotype)
    assert (node.get_id(), node.get_label(), node.get_preferred_id()) == (
        pid,
        ABUNDANCE,
        f"phenotype_{pid}",
    )
    assert node.get_properties() == {
        "graph_level": "node",
        "label_name": "fluorescence_intensity",
        "label_statistic_name": "fluorescence_intensity_se",
        "fluorescence_intensity": 227.7,
        "fluorescence_intensity_se": None,
        "fluorescence_intensity_uncertainty": 91.69,
        "fluorescence_intensity_uncertainty_type": "sample_sd",
        "n_samples": None,
        "sample_unit": "cell",
        "tagged_protein": "YDL126C",
        "fluorophore": "GFP",
        "readout": "microscopy_fluorescence",
        "intensity_units": "arbitrary units",
        "replicate_id": "Repeat 2",
        "fold_change": None,
        "fold_change_scale": None,
        "fold_change_reference_basis": None,
        "id": pid,
        "preferred_id": f"phenotype_{pid}",
    }


def test_abundance_without_a_spread_projects_its_type_and_unit_as_none() -> None:
    phenotype = _intensity(
        fluorescence_intensity_uncertainty=None,
        fluorescence_intensity_uncertainty_type=None,
        sample_unit=None,
        replicate_id=None,
    )
    properties = CellAdapter._gfp_fluorescence_abundance_properties(phenotype)
    absent = (
        "fluorescence_intensity_uncertainty",
        "fluorescence_intensity_uncertainty_type",
        "sample_unit",
        "replicate_id",
    )
    assert [properties[k] for k in absent] == [None] * len(absent)
    assert properties["fluorescence_intensity"] == 227.7


def test_abundance_projects_a_released_fold_change_with_its_scale_and_basis() -> None:
    phenotype = _intensity(
        replicate_id=None,
        fold_change=0.91,
        fold_change_scale=s.FoldChangeScale.linear,
        fold_change_reference_basis="Control",
    )
    properties = CellAdapter._gfp_fluorescence_abundance_properties(phenotype)
    assert (
        properties["fold_change"],
        properties["fold_change_scale"],
        properties["fold_change_reference_basis"],
    ) == (0.91, "linear", "Control")


def test_localization_node_serves_the_released_terms_as_one_json_string() -> None:
    phenotype = _call()
    node = _node(
        CellAdapter._protein_localization_phenotype_node, phenotype, LOCALIZATION
    )
    pid = _sha(phenotype)
    assert (node.get_id(), node.get_label(), node.get_preferred_id()) == (
        pid,
        LOCALIZATION,
        f"phenotype_{pid}",
    )
    assert node.get_properties() == {
        "graph_level": "node",
        "label_name": "localization",
        "label_statistic_name": None,
        # released order kept: 'nucleus,cytosol' is not 'cytosol,nucleus'
        "localization": '["nucleus", "cytosol"]',
        "tagged_protein": "YPR188C",
        "fluorophore": "GFP",
        "readout": "microscopy_fluorescence",
        "assignment_method": "manual assignment from images",
        "replicate_id": None,
        "id": pid,
        "preferred_id": f"phenotype_{pid}",
    }


@pytest.mark.parametrize(
    ("label", "getter", "phenotypes"),
    [
        (
            ABUNDANCE,
            "_get_gfp_fluorescence_abundance_phenotype_reference_nodes",
            [_intensity(), _intensity(), _intensity(fluorescence_intensity=1.0)],
        ),
        (
            LOCALIZATION,
            "_get_protein_localization_phenotype_reference_nodes",
            [_call(), _call(), _call(localization=["ER"])],
        ),
    ],
)
def test_reference_nodes_are_one_per_distinct_reference_phenotype(
    label: str, getter: str, phenotypes: list[Any]
) -> None:
    adapter = CellAdapter.__new__(CellAdapter)
    adapter.dataset = cast(
        Any,
        SimpleNamespace(
            experiment_reference_index=[
                SimpleNamespace(reference=SimpleNamespace(phenotype_reference=p))
                for p in phenotypes
            ]
        ),
    )
    nodes = getattr(adapter, getter)()
    assert [n.get_id() for n in nodes] == [_sha(phenotypes[0]), _sha(phenotypes[2])]
    assert [n.get_label() for n in nodes] == [label, label]
    assert [n.get_preferred_id() for n in nodes] == [label, label]


@pytest.mark.parametrize(
    ("label", "properties"),
    [
        (ABUNDANCE, CellAdapter._gfp_fluorescence_abundance_properties(_intensity())),
        (LOCALIZATION, CellAdapter._protein_localization_properties(_call())),
    ],
)
def test_adapter_properties_are_exactly_the_schema_declared_ones(
    label: str, properties: dict[str, Any]
) -> None:
    declared = SCHEMA[label]
    assert declared["is_a"] == "phenotypic feature"
    assert declared["represented_as"] == "node"
    assert list(properties) == list(declared["properties"])
    assert not NODE_BOOKKEEPING & set(properties)
    assert label in SCHEMA["phenotype member of"]["source"]
