# tests/torchcell/datamodels/test_schema_fusion_fluorescence
# [[tests.torchcell.datamodels.test_schema_fusion_fluorescence]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datamodels/test_schema_fusion_fluorescence
"""The fusion-fluorescence abundance and protein-localization leaves (#1468)."""

from __future__ import annotations

import math
from typing import Any

import pytest
from pydantic import ValidationError

from torchcell.datamodels import schema as s


def _abundance(**overrides: Any) -> s.GfpFluorescenceAbundancePhenotype:
    fields: dict[str, Any] = {
        "fluorescence_intensity": 13.5,
        "tagged_protein": "YOR367W",
        "fluorophore": "GFP",
        "readout": s.ReporterReadout.microscopy_fluorescence,
        "intensity_units": "a.u.",
    }
    fields.update(overrides)
    return s.GfpFluorescenceAbundancePhenotype(**fields)


def _localization(**overrides: Any) -> s.ProteinLocalizationPhenotype:
    fields: dict[str, Any] = {
        "localization": ["nucleus", "cytosol"],
        "tagged_protein": "YJL035C",
        "fluorophore": "GFP",
        "readout": s.ReporterReadout.microscopy_fluorescence,
        "assignment_method": "manual assignment from images",
    }
    fields.update(overrides)
    return s.ProteinLocalizationPhenotype(**fields)


def test_abundance_stores_a_cell_sd_without_a_cell_count() -> None:
    phenotype = _abundance(
        fluorescence_intensity_uncertainty=3.6,
        fluorescence_intensity_uncertainty_type=s.UncertaintyType.sample_sd,
        sample_unit=s.SampleUnit.cell,
    )
    assert phenotype.fluorescence_intensity == 13.5
    assert phenotype.fluorescence_intensity_uncertainty == 3.6
    assert phenotype.n_samples is None
    assert phenotype.fluorescence_intensity_se is None
    assert phenotype.label_name == "fluorescence_intensity"
    assert phenotype.label_statistic_name == "fluorescence_intensity_se"
    assert phenotype.graph_level == "node"
    assert phenotype.replicate_id is None


def test_abundance_derives_the_se_when_the_cell_count_is_given() -> None:
    phenotype = _abundance(
        fluorescence_intensity_uncertainty=3.6,
        fluorescence_intensity_uncertainty_type="sample_sd",
        sample_unit="cell",
        n_samples=36,
        replicate_id="Repeat 1",
    )
    assert phenotype.fluorescence_intensity_se == pytest.approx(0.6)
    assert phenotype.replicate_id == "Repeat 1"
    stated = _abundance(
        fluorescence_intensity_uncertainty=3.6,
        fluorescence_intensity_uncertainty_type="standard_error",
        fluorescence_intensity_se=0.25,
    )
    assert stated.fluorescence_intensity_se == 0.25
    as_is = _abundance(
        fluorescence_intensity_uncertainty=0.4,
        fluorescence_intensity_uncertainty_type="standard_error",
    )
    assert as_is.fluorescence_intensity_se == 0.4


def test_abundance_stores_a_released_fold_change_with_scale_and_basis() -> None:
    phenotype = _abundance(
        fold_change=0.91,
        fold_change_scale="linear",
        fold_change_reference_basis="Control",
    )
    assert (
        phenotype.fold_change,
        phenotype.fold_change_scale,
        phenotype.fold_change_reference_basis,
    ) == (0.91, s.FoldChangeScale.linear, "Control")
    assert _abundance().fold_change is None


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"fluorescence_intensity": math.nan}, "must be finite"),
        ({"fluorescence_intensity": math.inf}, "must be finite"),
        ({"n_samples": 0}, "n_samples must be a positive integer"),
        ({"tagged_protein": " "}, "tagged_protein cannot be empty"),
        ({"fluorophore": ""}, "fluorophore cannot be empty"),
        ({"intensity_units": ""}, "intensity_units cannot be empty"),
        (
            {"fluorescence_intensity_uncertainty": 1.0},
            "must both be set or both be None",
        ),
        (
            {
                "fluorescence_intensity_uncertainty": -1.0,
                "fluorescence_intensity_uncertainty_type": "standard_error",
            },
            "must be >= 0",
        ),
        (
            {
                "fluorescence_intensity_uncertainty": 1.0,
                "fluorescence_intensity_uncertainty_type": "sample_sd",
            },
            "sample_unit is required",
        ),
        ({"fold_change": 1.2}, "must all be set or all be None"),
        (
            {"fold_change_scale": "linear", "fold_change_reference_basis": "Control"},
            "must all be set or all be None",
        ),
        (
            {
                "fold_change": math.inf,
                "fold_change_scale": "linear",
                "fold_change_reference_basis": "Control",
            },
            "fold_change must be finite",
        ),
        (
            {
                "fold_change": 1.2,
                "fold_change_scale": "linear",
                "fold_change_reference_basis": " ",
            },
            "fold_change_reference_basis cannot be blank",
        ),
    ],
)
def test_abundance_refuses(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _abundance(**overrides)


def test_abundance_validates_a_non_mapping_as_pydantic_does() -> None:
    with pytest.raises(ValidationError):
        s.GfpFluorescenceAbundancePhenotype.model_validate(["not", "a", "mapping"])


def test_localization_keeps_the_released_terms_in_order() -> None:
    phenotype = _localization()
    assert phenotype.localization == ["nucleus", "cytosol"]
    assert phenotype.label_name == "localization"
    assert phenotype.label_statistic_name is None
    assert _localization(localization=["below threshold"]).localization == [
        "below threshold"
    ]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"localization": []}, "localization cannot be empty"),
        ({"localization": ["nucleus", ""]}, "is empty or padded"),
        ({"localization": [" cytosol"]}, "is empty or padded"),
        ({"localization": ["ER", "ER"]}, "repeats a term"),
        ({"tagged_protein": ""}, "tagged_protein cannot be empty"),
        ({"fluorophore": " "}, "fluorophore cannot be empty"),
        ({"assignment_method": ""}, "assignment_method cannot be empty"),
    ],
)
def test_localization_refuses(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _localization(**overrides)


def test_both_families_are_registered_in_the_type_maps() -> None:
    assert (
        s.EXPERIMENT_TYPE_MAP["gfp_fluorescence_abundance"]
        is s.GfpFluorescenceAbundanceExperiment
    )
    assert (
        s.EXPERIMENT_REFERENCE_TYPE_MAP["gfp_fluorescence_abundance"]
        is s.GfpFluorescenceAbundanceExperimentReference
    )
    assert (
        s.EXPERIMENT_TYPE_MAP["protein_localization"] is s.ProteinLocalizationExperiment
    )
    assert (
        s.EXPERIMENT_REFERENCE_TYPE_MAP["protein_localization"]
        is s.ProteinLocalizationExperimentReference
    )
    assert (
        s.GfpFluorescenceAbundanceExperiment.model_fields["experiment_type"].default
        == "gfp_fluorescence_abundance"
    )
    assert (
        s.ProteinLocalizationExperimentReference.model_fields[
            "experiment_reference_type"
        ].default
        == "protein_localization"
    )
