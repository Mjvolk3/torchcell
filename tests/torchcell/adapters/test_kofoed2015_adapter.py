# tests/torchcell/adapters/test_kofoed2015_adapter.py
# [[tests.torchcell.adapters.test_kofoed2015_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_kofoed2015_adapter.py
"""``torchcell.adapters.kofoed2015_adapter`` constructor tests on name-only datasets.

The two adapters add no node or edge builder of their own; what each adds is the conf
it loads (the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The checks
are ``_adapter_init_harness``'s: the exact conf rebuilt from the dataset's graph shape,
the wiring, and the refusal of a missing conf. The node tests below pin what the two
phenotype builders project from a record shaped like the loader's.
"""

from __future__ import annotations

import json

import pytest

import torchcell.adapters.kofoed2015_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.kofoed2015_adapter import (
    BarcodeIntensityKofoed2015Adapter,
    PBodyKofoed2015Adapter,
)
from torchcell.datamodels.morphology_features import (
    KOFOED2015_PBODY_ASSAY,
    KOFOED2015_PBODY_SYMBOL,
)
from torchcell.datamodels.schema import (
    AssayType,
    EnvironmentResponsePhenotype,
    MeasurementType,
    MorphologyPhenotype,
    SampleUnit,
)
from torchcell.datasets.scerevisiae import kofoed2015 as k
from torchcell.datasets.scerevisiae.kofoed2015 import (
    BarcodeIntensityKofoed2015Dataset,
    PBodyKofoed2015Dataset,
)

_INIT_CASES = [
    AdapterCase(
        BarcodeIntensityKofoed2015Adapter,
        "barcode_intensity_kofoed2015_adapter.yaml",
        Shape("environment response phenotype"),
        BarcodeIntensityKofoed2015Dataset,
    ),
    AdapterCase(
        PBodyKofoed2015Adapter,
        "pbody_kofoed2015_adapter.yaml",
        Shape("bacterial morphology phenotype"),
        PBodyKofoed2015Dataset,
    ),
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf each constructor loads is exactly the one its dataset's shape needs.

    * ``BarcodeIntensityKofoed2015Adapter``: ``environment response phenotype``;
      gene-keyed genotype with perturbation nodes; no environment perturbation.
    * ``PBodyKofoed2015Adapter``: ``bacterial morphology phenotype`` (the graph class
      of ``MorphologyPhenotype``); gene-keyed genotype with perturbation nodes; no
      environment perturbation.

    Each adapter is checked against the dataset ``dataset_adapter_map`` pairs it with,
    the conf order is the registration order, no edge dangles, every chunked entity
    node is linked and the phenotype method matches the dataset's ``experiment_class``.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)


def test_a_barcode_intensity_projects_its_value_tag_and_released_sd() -> None:
    """A 37 C record: the mean, the SE its SD and n give, and the tag."""
    phenotype = EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.barcode_intensity,
        assay_type=k._ASSAY.value,
        environment_response=1234.5,
        environment_response_uncertainty=67.8,
        environment_response_uncertainty_type=k._STDEV_HEADER.value,
        n_samples=k._TRIPLICATE.value,
        sample_unit=SampleUnit.biological_replicate,
        units=k.GROWTH_UNITS,
        replicate_id="uptag",
    )
    props = CellAdapter._environment_response_properties(phenotype)
    assert props["measurement_type"] == "barcode_intensity"
    assert props["environment_response"] == 1234.5
    # the node's se column is derived from the released sample SD and n = 3; the SD
    # itself travels in the Experiment blob
    assert props["environment_response_se"] == pytest.approx(67.8 / 3**0.5)
    assert phenotype.environment_response_uncertainty == 67.8
    assert props["replicate_id"] == "uptag"


def test_a_scrapate_reference_projects_no_value() -> None:
    """The pool at time 0 has no control, so its reference node carries no response."""
    phenotype = EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.barcode_intensity,
        assay_type=AssayType.other,
        environment_response=None,
        units=k.SCRAPATE_UNITS,
        provenance_gaps=[
            k._gap("environment_response"),
            k._gap("n_samples"),
            k._gap("sample_unit"),
        ],
    )
    props = CellAdapter._environment_response_properties(phenotype)
    assert props["environment_response"] is None
    assert props["measurement_type"] == "barcode_intensity"


def test_the_pbody_fraction_is_projected_under_its_assay_with_the_cell_count() -> None:
    """The one feature rides as JSON beside the assay that names it; N is n_samples."""
    phenotype = MorphologyPhenotype(
        assay=KOFOED2015_PBODY_ASSAY.name,
        morphology={KOFOED2015_PBODY_SYMBOL: 0.25},
        n_samples=120,
        sample_unit=SampleUnit.cell,
    )
    props = CellAdapter._bacterial_morphology_properties(phenotype)
    assert props["assay"] == "kofoed2015_lsm1_gfp_pbody"
    assert json.loads(props["morphology"]) == {"Percent of cells with P-bodies": 0.25}
    assert props["morphology_coefficient_of_variation"] is None
    assert (props["n_samples"], props["sample_unit"]) == (120, "cell")


def test_the_two_perturbations_of_a_pbody_genotype_are_distinct_nodes() -> None:
    """The ts allele and the LSM1-GFP tag are two released-identifier perturbations."""
    allele = k.ts_allele("YAL001C", "tfc3-ts")
    tag = k.lsm1_gfp()
    assert allele.model_dump() != tag.model_dump()
    assert tag.released_kind == "fluorescent_protein_tag"
