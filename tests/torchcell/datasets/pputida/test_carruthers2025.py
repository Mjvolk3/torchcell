# tests/torchcell/datasets/pputida/test_carruthers2025.py
# [[tests.torchcell.datasets.pputida.test_carruthers2025]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/pputida/test_carruthers2025.py
"""The Carruthers 2025 P. putida CRISPRi isoprenol loaders.

Synthetic tests run everywhere: they exercise the construct parser, the titer and
proteome aggregations, the chassis and pathway builders against a recording fake genome,
the retention arithmetic, and the two schema behaviors this loader had to design around
(``ConcentrationUnit`` has no ``mg/L`` member, and a ``CultureEnvironment`` placed in
``ProductTiterExperiment.environment`` is dumped without its culture-protocol slots).

The ``@pytest.mark.data`` tests read the real ``$DATA_ROOT``: they pin the raw mirror's
recorded digests against the module constants, reconcile the chassis symbols and the
guide targets against the deposited KT2440 annotation, and run L0 to L4 over both built
LMDBs. They are skipped unless the mirror, the KT2440 tier cache and the built stores
are all present.

Derived expectations for the pinned Source Data workbook, every one measured on
sha256 ``1b3a7ab5...``: 1,506 released cultures, of which 90 are controls (18 in DBTL0
and 12 in each of DBTL1-6); 465 ``(construct, cycle)`` strains, 458 with three
replicates and 7 with six; 121 distinct guide targets, all current KT2440 locus tags;
and 20 proteome samples over 1,501 protein keys, of which 1,424 survive into a record's
abundance map.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import os.path as osp
import re
import shutil
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd
import pytest
from pydantic import ValidationError

import torchcell.datasets.pputida.carruthers2025 as c25
from torchcell.datamodels.media import M9_NREL_CARRUTHERS2025
from torchcell.datamodels.schema import (
    AlleleEdit,
    ConcentrationUnit,
    CultureEnvironment,
    DeletionStrainPerturbation,
    EndpointRule,
    Genotype,
    ProductTiterExperiment,
    ProductTiterExperimentReference,
    ProteinAbundanceExperiment,
    ProteinAbundancePhenotype,
    SampleUnit,
    SmallMoleculePerturbation,
    StrainReferenceGenome,
    UncertaintyType,
)
from torchcell.datasets.bacteria_common import (
    LocusTagResolutionError,
    UniProtLocusCrosswalk,
    resolve_uniprot_accessions,
)
from torchcell.literature.manifest import (
    ROLE_RAW_DATA,
    ROLE_SI_DATA,
    Manifest,
    RetrievalMethod,
)
from torchcell.verification.report import Level, VerificationReport
from torchcell.verification.sourced import ProvenanceGapReason


# --------------------------------------------------------------------------- #
# Synthetic: the construct parser
# --------------------------------------------------------------------------- #
def test_parse_construct_splits_a_multi_guide_array_into_its_locus_tags() -> None:
    """An array name is its ``PP_`` tags in released order, with no residue."""
    tags, extras = c25.parse_construct("PP_0528_PP_0751_PP_0812_PP_0815")
    assert tags == ("PP_0528", "PP_0751", "PP_0812", "PP_0815")
    assert extras == ()


def test_parse_construct_keeps_a_non_targeting_filler_out_of_the_tags() -> None:
    """``NT1`` occupies an array position but perturbs no gene, so it is not a target."""
    assert c25.parse_construct("PP_1607_NT1") == (("PP_1607",), ("NT1",))
    assert c25.parse_construct("PP_4194_NT2") == (("PP_4194",), ("NT2",))


def test_parse_construct_on_a_single_guide_name() -> None:
    """A single-guide construct is one tag and nothing else."""
    assert c25.parse_construct("PP_0815") == (("PP_0815",), ())


# --------------------------------------------------------------------------- #
# Synthetic: the titer phenotype
# --------------------------------------------------------------------------- #
def test_titer_phenotype_stores_one_cultures_value_with_its_released_label() -> None:
    """A record is ONE culture: the released number, n = 1, no dispersion."""
    pheno = c25.titer_phenotype(818.6499, "PP_0751_PP_0813_PP_0815-R1")
    assert pheno.titer == 818.6499
    assert pheno.titer_uncertainty is None
    assert pheno.titer_uncertainty_type is None
    assert pheno.titer_se is None
    assert pheno.n_samples == 1
    assert pheno.sample_unit is SampleUnit.biological_replicate
    assert pheno.replicate_id == "PP_0751_PP_0813_PP_0815-R1"
    assert pheno.quantification_method == "GC-FID"


def test_titer_phenotype_stores_the_source_number_in_the_identical_microgram_unit() -> (
    None
):
    """mg/L is stored verbatim as ug/mL, which is the same quantity exactly."""
    pheno = c25.titer_phenotype(818.6499, "PP_0751-R1")
    assert pheno.titer_unit is ConcentrationUnit.ug_per_ml
    assert "mg/L" not in {unit.value for unit in ConcentrationUnit}
    assert pheno.titer == 818.6499


def test_titer_phenotype_gaps_the_uncertainty_the_yield_and_the_productivity() -> None:
    """Six typed absences, not six silent Nones."""
    pheno = c25.titer_phenotype(1.0, "PP_0751-R1")
    assert pheno.gapped_fields() == {
        "titer_uncertainty",
        "titer_uncertainty_type",
        "product_yield",
        "product_yield_unit",
        "productivity",
        "productivity_unit",
    }
    assert pheno.product_yield is None
    assert pheno.productivity is None
    reasons = {gap.field: gap.reason for gap in pheno.provenance_gaps}
    # One culture has no dispersion of its own; the yield and productivity were never
    # reported. The two absences are different facts, so they carry different reasons.
    assert reasons["titer_uncertainty"] is (
        ProvenanceGapReason.not_applicable_single_measurement
    )
    assert reasons["titer_uncertainty_type"] is (
        ProvenanceGapReason.not_applicable_single_measurement
    )
    assert {reasons[field] for field in ("product_yield", "productivity")} == {
        ProvenanceGapReason.not_reported_by_primary
    }


def test_titer_phenotype_refuses_a_culture_with_no_released_label() -> None:
    """A per-culture record must carry the source's own label for that culture."""
    with pytest.raises(RuntimeError, match="the source's own label"):
        c25.titer_phenotype(100.0, "")


def test_titer_reference_phenotype_states_the_groups_mean_sd_and_n() -> None:
    """The only aggregate of the family: mean, sample SD, n, and no replicate_id."""
    pheno = c25.titer_reference_phenotype([100.0, 110.0, 120.0])
    assert pheno.titer == pytest.approx(110.0)
    assert pheno.titer_uncertainty == pytest.approx(10.0)
    assert pheno.titer_uncertainty_type is UncertaintyType.sample_sd
    assert pheno.n_samples == 3
    assert pheno.sample_unit is SampleUnit.biological_replicate
    assert pheno.titer_se == pytest.approx(10.0 / math.sqrt(3))
    assert pheno.replicate_id is None
    assert pheno.gapped_fields() == {
        "product_yield",
        "product_yield_unit",
        "productivity",
        "productivity_unit",
    }


def test_titer_reference_phenotype_refuses_a_single_culture() -> None:
    """One culture has no sample SD, so it cannot be an aggregate summary."""
    with pytest.raises(RuntimeError, match="at least two cultures"):
        c25.titer_reference_phenotype([100.0])


def test_the_product_is_the_compound_layers_isoprenol_with_its_identity() -> None:
    """The product goes through the shared resolver, whose table now carries isoprenol.

    The row (PubChem CID 12988, curated on
    ``compound_identity_inputs/bioproduction.txt``) is what makes this titer and a
    tolerance screen dosing the same molecule one compound node, rather than two
    joinable only by name. Before it, the product carried a typed gap on ``inchikey``.
    """
    product = c25.isoprenol_product()
    assert product.name == "isoprenol"
    assert product.inchikey == "CPJRRXSHAYUTGL-UHFFFAOYSA-N"
    assert (product.pubchem_cid, product.chebi_id) == (12988, "CHEBI:62898")
    assert product.gapped_fields() == set()


# --------------------------------------------------------------------------- #
# Synthetic: the pathway and the guides
# --------------------------------------------------------------------------- #
def test_the_five_pathway_genes_carry_the_verbatim_plasmid_tokens_and_their_organisms() -> (
    None
):
    """Identifier, host namespace, organism and promoter, all from mirrored bytes."""
    by_token = {p.systematic_gene_name: p for p in c25.pathway_perturbations()}
    assert set(by_token) == {"MvaSEf", "MvaEEf", "MKMm", "PMDScHKQ", "AphA"}
    assert by_token["PMDScHKQ"].source_organism == "Saccharomyces cerevisiae"
    assert by_token["PMDScHKQ"].variant == "HKQ"
    assert by_token["MvaSEf"].source_organism == "Enterococcus faecalis"
    assert by_token["MKMm"].source_organism == "Methanosarcina mazei"
    assert by_token["AphA"].source_organism == "Escherichia coli"
    assert {p.promoter_name for p in (by_token["MvaSEf"], by_token["MvaEEf"])} == {
        "PBAD"
    }
    assert {by_token[t].promoter_name for t in ("MKMm", "PMDScHKQ", "AphA")} == {
        "Ptrc1-O"
    }
    for pert in by_token.values():
        assert pert.is_heterologous is True
        assert pert.localization == "episomal_replicon"
        assert pert.construct_name == "pIY670"
        assert pert.copy_number == 1.0
        assert pert.gene_namespace == "pputida_kt2440_locus_tag"
        assert pert.pathway_name == "isoprenol via the IPP-bypass mevalonate pathway"


def test_every_pathway_token_appears_in_the_quoted_plasmid_description() -> None:
    """The stored identifiers cannot drift away from the quote they come from."""
    parts = str(c25.PIY670_PARTS.value)
    for gene in c25.PATHWAY_GENES:
        assert str(gene["token"]) in parts


def test_pathway_perturbations_refuses_a_token_the_quoted_description_lost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A quote edit that drops a part is caught, not silently stored."""
    monkeypatch.setattr(
        c25,
        "PATHWAY_GENES",
        (*c25.PATHWAY_GENES, {**c25.PATHWAY_GENES[0], "token": "Nope"}),
    )
    with pytest.raises(RuntimeError, match="is not in the quoted pIY670 description"):
        c25.pathway_perturbations()


def test_a_crispri_perturbation_carries_dcas9_one_guide_and_no_released_spacer() -> (
    None
):
    """The spacers were never released, so ``guide_sequence`` stays None."""
    pert = c25.crispri_perturbation("PP_0815", "PP_0815")
    assert pert.perturbation_type == "crispr_interference"
    assert pert.gene_namespace == "pputida_kt2440_locus_tag"
    assert pert.crispr is not None
    assert pert.crispr.effector == "dCas9"
    assert pert.crispr.guide_sequence is None
    assert pert.crispr.n_guides == 1
    assert pert.expression_direction == "decreased"
    assert pert.crispr.effector_vector_name is None
    assert pert.crispr.effector_vector_accession is None


def test_a_crispri_perturbation_refuses_a_yeast_systematic_name() -> None:
    """The bacterial leaf keeps the identifier families apart."""
    with pytest.raises(ValidationError):
        c25.crispri_perturbation("YAL001C", "TFC3")


# --------------------------------------------------------------------------- #
# Synthetic: the dCas9 vector each culture carries (#1216)
# --------------------------------------------------------------------------- #
def _write_array_workbook(
    path: Path, rows: list[tuple[str, str, int, int, int, str]]
) -> None:
    """Supplementary Table 4 in the released shape: title, blank row, header, rows."""
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append([c25.ARRAY_TABLE_TITLE])
    sheet.append([None])
    # The released header carries stray whitespace, which the reader strips.
    sheet.append(
        [
            "Plasmid Name",
            "  JBEI Accession No.",
            "DBTL Cycle",
            "Construct ",
            "# sgRNAs",
            "Vector",
        ]
    )
    for row in rows:
        sheet.append(list(row))
    book.save(path)


def _write_plasmid_workbook(path: Path, rows: list[tuple[str, str, str, str]]) -> None:
    """Supplementary Table 3 in the released shape."""
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append([c25.PLASMID_TABLE_TITLE])
    sheet.append([None])
    sheet.append(
        [
            "Plasmid",
            "JBEI Accession No.",
            "Plasmid Description",
            "Supplementary Reference ",
        ]
    )
    for row in rows:
        sheet.append(list(row))
    book.save(path)


_SYNTHETIC_PLASMIDS = [
    ("pIY989", "JBx_249165", "pRSF1010-Gm-NagR-pNagAa-dCas9-thrLABC-sfGFP", "1"),
    (
        "pDBTL3-6_Vector",
        "JBx_273384",
        "pRSF1010-Gm-L7-NagR-pNagAa-dCas9-thrLABC-sfGFP",
        "This study",
    ),
]


def _synthetic_arrays(
    vector_by_cycle: dict[int, str],
) -> list[tuple[str, str, int, int, int, str]]:
    """``EXPECTED_ARRAYS_PER_CYCLE`` arrays in each of the six cycles."""
    rows = []
    for cycle in c25.ARRAY_CYCLES:
        for index in range(1, c25.EXPECTED_ARRAYS_PER_CYCLE + 1):
            rows.append(
                (
                    f"PP_{cycle:04d}_{index:04d}",
                    f"JBx_{cycle}{index:05d}",
                    cycle,
                    index,
                    2,
                    vector_by_cycle[cycle],
                )
            )
    return rows


def test_the_vector_of_each_cycle_comes_from_the_released_vector_column(
    tmp_path: Path,
) -> None:
    """The ``Vector`` cell is read per cycle and joined to its plasmid row.

    The repaired vector is the case the join has to handle: Supplementary Table 4 spells
    it ``DBTL3-6_Vector`` and Supplementary Table 3 spells the same plasmid
    ``pDBTL3-6_Vector``, so the accession is resolved through the leading ``p``.
    """
    arrays_path = tmp_path / "arrays.xlsx"
    plasmids_path = tmp_path / "plasmids.xlsx"
    _write_array_workbook(
        arrays_path,
        _synthetic_arrays(
            {1: "pIY989", 2: "pIY989", **dict.fromkeys((3, 4, 5, 6), "DBTL3-6_Vector")}
        ),
    )
    _write_plasmid_workbook(plasmids_path, _SYNTHETIC_PLASMIDS)
    arrays = c25.read_array_rows(str(arrays_path))
    plasmids = c25.read_plasmid_rows(str(plasmids_path))
    assert len(arrays) == c25.EXPECTED_BUILT_ARRAYS
    vectors = c25.dcas9_vectors_by_cycle(arrays, plasmids)
    assert {cycle: vector.name for cycle, vector in vectors.items()} == {
        1: "pIY989",
        2: "pIY989",
        3: "DBTL3-6_Vector",
        4: "DBTL3-6_Vector",
        5: "DBTL3-6_Vector",
        6: "DBTL3-6_Vector",
    }
    # pIY989's released cell is corrected; the repaired vector's is stored verbatim.
    assert vectors[2].released_accession == "JBx_249165"
    assert vectors[2].accession == "JBx_249567"
    assert vectors[2].accession_was_corrected
    assert vectors[2].plasmid_table_name == "pIY989"
    assert vectors[3].released_accession == "JBx_273384"
    assert vectors[3].accession == "JBx_273384"
    assert not vectors[3].accession_was_corrected
    assert vectors[3].plasmid_table_name == "pDBTL3-6_Vector"
    assert "L7" in vectors[3].description and "L7" not in vectors[2].description


def test_a_crispri_perturbation_carries_the_released_vector_name_and_accession(
    tmp_path: Path,
) -> None:
    """The vector reaches the record's ``CrisprConstruct``, verbatim."""
    arrays_path = tmp_path / "arrays.xlsx"
    plasmids_path = tmp_path / "plasmids.xlsx"
    _write_array_workbook(
        arrays_path,
        _synthetic_arrays(
            {1: "pIY989", 2: "pIY989", **dict.fromkeys((3, 4, 5, 6), "DBTL3-6_Vector")}
        ),
    )
    _write_plasmid_workbook(plasmids_path, _SYNTHETIC_PLASMIDS)
    vectors = c25.dcas9_vectors_by_cycle(
        c25.read_array_rows(str(arrays_path)), c25.read_plasmid_rows(str(plasmids_path))
    )
    pert = c25.crispri_perturbation("PP_0815", "PP_0815", vectors[4])
    assert pert.crispr is not None
    assert pert.crispr.effector_vector_name == "DBTL3-6_Vector"
    assert pert.crispr.effector_vector_accession == "JBx_273384"
    # pIY989 keeps its released NAME and carries the corrected accession.
    pre_repair = c25.crispri_perturbation("PP_0815", "PP_0815", vectors[1])
    assert pre_repair.crispr is not None
    assert pre_repair.crispr.effector_vector_name == "pIY989"
    assert pre_repair.crispr.effector_vector_accession == "JBx_249567"
    # The cycles the table does not cover carry no vector, never a guessed one.
    assert (
        c25.dcas9_vectors_by_cycle(
            c25.read_array_rows(str(arrays_path)),
            c25.read_plasmid_rows(str(plasmids_path)),
        ).get(c25.DBTL0_CYCLE)
        is None
    )


def test_a_cycle_whose_arrays_name_two_vectors_refuses_a_per_cycle_join(
    tmp_path: Path,
) -> None:
    """A mixed cycle means the join is not per cycle, so flattening it is refused."""
    arrays_path = tmp_path / "arrays.xlsx"
    plasmids_path = tmp_path / "plasmids.xlsx"
    rows = _synthetic_arrays(
        {1: "pIY989", 2: "pIY989", **dict.fromkeys((3, 4, 5, 6), "DBTL3-6_Vector")}
    )
    name, accession, cycle, index, n_guides, _ = rows[0]
    rows[0] = (name, accession, cycle, index, n_guides, "DBTL3-6_Vector")
    _write_array_workbook(arrays_path, rows)
    _write_plasmid_workbook(plasmids_path, _SYNTHETIC_PLASMIDS)
    with pytest.raises(RuntimeError, match="more than one Vector per cycle"):
        c25.dcas9_vectors_by_cycle(
            c25.read_array_rows(str(arrays_path)),
            c25.read_plasmid_rows(str(plasmids_path)),
        )


def test_a_vector_with_no_plasmid_row_has_no_accession_and_is_refused(
    tmp_path: Path,
) -> None:
    """Without its Supplementary Table 3 row a vector has no released accession."""
    arrays_path = tmp_path / "arrays.xlsx"
    plasmids_path = tmp_path / "plasmids.xlsx"
    _write_array_workbook(
        arrays_path,
        _synthetic_arrays(
            {1: "pIY989", 2: "pIY989", **dict.fromkeys((3, 4, 5, 6), "DBTL3-6_Vector")}
        ),
    )
    _write_plasmid_workbook(plasmids_path, _SYNTHETIC_PLASMIDS[:1])
    with pytest.raises(RuntimeError, match="matches 0 Supplementary Table 3 plasmids"):
        c25.dcas9_vectors_by_cycle(
            c25.read_array_rows(str(arrays_path)),
            c25.read_plasmid_rows(str(plasmids_path)),
        )


def test_a_vector_whose_description_names_no_dcas9_is_refused(tmp_path: Path) -> None:
    """The Vector cell must name a dCas9-harboring plasmid, not any plasmid."""
    arrays_path = tmp_path / "arrays.xlsx"
    plasmids_path = tmp_path / "plasmids.xlsx"
    _write_array_workbook(
        arrays_path, _synthetic_arrays(dict.fromkeys(c25.ARRAY_CYCLES, "pIY989"))
    )
    _write_plasmid_workbook(
        plasmids_path, [("pIY989", "JBx_249165", "pRSF1010-Gm-mCherry", "1")]
    )
    with pytest.raises(RuntimeError, match="does not name dCas9"):
        c25.dcas9_vectors_by_cycle(
            c25.read_array_rows(str(arrays_path)),
            c25.read_plasmid_rows(str(plasmids_path)),
        )


def test_the_array_table_header_is_asserted_before_a_row_is_read(
    tmp_path: Path,
) -> None:
    """A renamed column means the pinned workbook is not the one this loader reads."""
    path = tmp_path / "arrays.xlsx"
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append([c25.ARRAY_TABLE_TITLE])
    sheet.append([None])
    sheet.append(
        [
            "Plasmid Name",
            "JBEI Accession No.",
            "DBTL Cycle",
            "Construct",
            "# sgRNAs",
            "Backbone",
        ]
    )
    book.save(path)
    with pytest.raises(RuntimeError, match="Supplementary Table 4 header changed"):
        c25.read_array_rows(str(path))


def test_the_vector_gap_is_typed_and_points_at_the_table_it_looked_in() -> None:
    """The absence of a released vector cell is a typed gap, never a silent None."""
    gap = c25.dcas9_vector_gap()
    assert gap.field == "effector_vector_name"
    assert gap.reason == ProvenanceGapReason.not_reported_by_primary
    assert gap.looked_in is not None
    assert gap.looked_in.source_uri == c25.ARRAYS_XLSX
    assert gap.looked_in.sha256 == c25.ARRAYS_SHA256


# --------------------------------------------------------------------------- #
# Synthetic: the environment, and why it is not a CultureEnvironment
# --------------------------------------------------------------------------- #
def test_the_production_environment_is_the_sourced_medium_temperature_and_duration() -> (
    None
):
    """M9-NREL at 24 C for 48 h, aerobic, with the 2 g/L L-arabinose inducer.

    A ``CultureEnvironment`` since the titer slot was narrowed, so the vessel it was
    grown in travels on the record instead of only in ``CULTURE_FORMAT``.
    """
    env = c25.production_environment()
    assert type(env) is CultureEnvironment
    assert env.culture_format is not None
    assert env.culture_format.vessel == "48-well BioLector flower plate"
    assert env.culture_format.working_volume_ul == pytest.approx(1500.0)
    assert env.culture_format.shaking_rpm == pytest.approx(1000.0)
    assert env.culture_format.endpoint is EndpointRule.fixed_duration
    assert [sv.quote for sv in env.culture_format.provenance] == [
        c25.CULTURE_FORMAT.quote
    ]
    assert env.media is M9_NREL_CARRUTHERS2025
    assert env.temperature is not None
    assert env.temperature.value == pytest.approx(24.0)
    assert env.duration_hours == pytest.approx(48.0)
    assert env.aerobicity == "aerobic"
    (inducer,) = env.perturbations
    assert isinstance(inducer, SmallMoleculePerturbation)
    assert inducer.compound.name == "L-arabinose"
    assert inducer.concentration.value == pytest.approx(2.0)
    assert inducer.concentration.unit is ConcentrationUnit.g_per_l


def test_the_titer_slot_keeps_the_protocol_and_the_proteome_slot_still_drops_it() -> (
    None
):
    """Both halves of the serialization rule, on the loader's own environment.

    pydantic serializes a field by its DECLARED type.
    ``ProductTiterExperiment.environment`` is now ``CultureEnvironment``, so the vessel,
    volume and shaking are dumped; ``ProteinAbundanceExperiment.environment``
    is still ``Environment``, so the same object there keeps them as python attributes
    and dumps without them, silently. That is why the narrowing had to be per family.
    """
    env = c25.production_environment()
    perturbations: list[Any] = list(c25.pathway_perturbations())
    titer = ProductTiterExperiment(
        dataset_name="probe",
        genotype=Genotype(perturbations=perturbations),
        environment=env,
        phenotype=c25.titer_phenotype(1.0, "PP_0751-R1"),
    )
    culture = titer.model_dump()["environment"]["culture_format"]
    assert culture["vessel"] == "48-well BioLector flower plate"
    assert culture["working_volume_ul"] == pytest.approx(1500.0)
    assert ProductTiterExperiment.model_validate(titer.model_dump()) == titer

    proteome = ProteinAbundanceExperiment(
        dataset_name="probe",
        genotype=Genotype(perturbations=perturbations),
        environment=env,
        phenotype=ProteinAbundancePhenotype(
            protein_abundance={"PP_0001": 1.0},
            n_replicates={"PP_0001": 3},
            measurement_type="dia_top3_peptide_counts_mean",
        ),
    )
    assert env.culture_format is not None
    assert "culture_format" not in proteome.model_dump()["environment"]


# --------------------------------------------------------------------------- #
# Synthetic: the proteome aggregation
# --------------------------------------------------------------------------- #
def test_the_proteome_replicate_phenotype_stores_one_replicates_cells() -> None:
    """A record is ONE (sample, replicate): n = 1 per key, no SE, a typed gap."""
    pheno = c25.ProteomeCarruthers2025Dataset._replicate_phenotype(
        {"PP_0001": 10.0, "PP_0002": 0.0}, "JBEI_OTS_PP_0378_48hr/R2"
    )
    assert pheno.protein_abundance == {"PP_0001": 10.0, "PP_0002": 0.0}
    assert pheno.protein_abundance_se is None
    assert pheno.n_replicates == {"PP_0001": 1, "PP_0002": 1}
    assert pheno.replicate_id == "JBEI_OTS_PP_0378_48hr/R2"
    assert pheno.measurement_type == "dia_nn_top3_peptide_signal_mean"
    assert pheno.gapped_fields() == {"protein_abundance_se"}
    [gap] = pheno.provenance_gaps
    assert gap.reason is ProvenanceGapReason.not_applicable_single_measurement


def test_the_proteome_aggregation_gives_the_mean_the_se_and_the_replicate_count() -> (
    None
):
    """The REFERENCE aggregate: SE is the sample SD over sqrt(n), n = 1 has no SE."""
    abundance, se, n_reps = c25.ProteomeCarruthers2025Dataset._aggregate(
        {"PP_0001": [10.0, 20.0, 30.0], "PP_0002": [5.0]}, "sample"
    )
    assert abundance == {"PP_0001": pytest.approx(20.0), "PP_0002": pytest.approx(5.0)}
    assert se["PP_0001"] == pytest.approx(10.0 / math.sqrt(3))
    assert math.isnan(se["PP_0002"])
    assert n_reps == {"PP_0001": 3, "PP_0002": 1}


def test_a_released_zero_abundance_is_kept_rather_than_imputed() -> None:
    """A 0 is the number the source reports for an undetected protein."""
    abundance, _, n_reps = c25.ProteomeCarruthers2025Dataset._aggregate(
        {"PP_0001": [0.0, 0.0, 0.0]}, "sample"
    )
    assert abundance["PP_0001"] == 0.0
    assert n_reps["PP_0001"] == 3


def test_the_proteome_sample_pattern_reads_a_target_out_of_every_released_sample_name() -> (
    None
):
    """The three released spellings of an off-target sample all yield their tag."""
    for sample, tag in (
        ("JBEI_OTS_PP_0378_48hr", "PP_0378"),
        ("JBEI_OTS_PP_0977_1_P4_48hr", "PP_0977"),
        ("JBEI_OTS_PP_3416_P4_48hr", "PP_3416"),
    ):
        match = c25.PROTEOME_SAMPLE_RE.match(sample)
        assert match is not None
        assert match.group("tag") == tag


# --------------------------------------------------------------------------- #
# Synthetic: retention arithmetic and the mirror helpers
# --------------------------------------------------------------------------- #
def test_build_accounting_refuses_a_drop_no_rule_accounts_for() -> None:
    """A record missing from the build with no rule naming it is a bug, not a build."""
    accounting = c25.BuildAccounting(
        dataset="d",
        source_rows=10,
        control_rows=0,
        candidate_records=5,
        kept_records=4,
        dropped_records=1,
        rules=[],
    )
    with pytest.raises(RuntimeError, match="records are missing from the build"):
        accounting.check()


def test_build_accounting_refuses_counts_that_do_not_add_up() -> None:
    """Kept + dropped must equal the candidate count."""
    accounting = c25.BuildAccounting(
        dataset="d",
        source_rows=10,
        control_rows=0,
        candidate_records=5,
        kept_records=4,
        dropped_records=0,
        rules=[],
    )
    with pytest.raises(RuntimeError, match="!= 5 candidates"):
        accounting.check()


def test_the_seven_pride_accessions_are_one_per_dbtl_cycle_and_all_distinct() -> None:
    """The campaign's proteomics sits in seven accessions; all seven are enumerated."""
    assert list(c25.PRIDE_ACCESSIONS) == [f"DBTL{n}" for n in range(7)]
    assert len(set(c25.PRIDE_ACCESSIONS.values())) == 7
    assert c25.PRIDE_ACCESSIONS["DBTL0"] == "PXD063733"
    assert c25.PRIDE_ACCESSIONS["DBTL6"] == "PXD063746"


def test_the_pmc_cloud_key_names_this_articles_bucket_prefix() -> None:
    """The retrieval is a bucket key, which is what makes it re-runnable."""
    assert c25.pmc_cloud_key(c25.SOURCE_DATA_FILENAME) == (
        "PMC12748988.1/41467_2025_66304_MOESM9_ESM.xlsx"
    )


def test_manifest_sha256_raises_on_a_path_the_manifest_does_not_list() -> None:
    """A mirror file with no manifest row cannot be pinned, so it refuses."""
    manifest = Manifest(citation_key=c25.CITATION_KEY)
    with pytest.raises(KeyError, match="not in the raw-mirror manifest"):
        c25.manifest_sha256(manifest, "si/nope.xlsx")


def _write_titer_workbook(path: Path, alt_titer: float) -> None:
    """A two-sheet workbook in the released shape, with a settable second-sheet value."""
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = c25.SHEET_TITER
    sheet.append(
        ["Line Name", "cycle", "is_control", "isoprenoli titer (mg/L)", "pass filter?"]
    )
    sheet.append(["PP_0815-R1", 0, "False", 100.0, "True"])
    alt = book.create_sheet(c25.SHEET_TITER_ALT)
    alt.append(["Line Name", "cycle", "is_control", "isoprenol (mg/L)", "category"])
    alt.append(["PP_0815-R1", 0, "False", alt_titer, "other"])
    book.save(path)


def test_read_titer_rows_parses_the_replicate_suffix_and_the_filter_flag(
    tmp_path: Path,
) -> None:
    """One released culture becomes one typed row."""
    path = tmp_path / "titer.xlsx"
    _write_titer_workbook(path, 100.0)
    (row,) = c25.read_titer_rows(str(path))
    assert row.construct_name == "PP_0815"
    assert row.cycle == 0
    assert row.replicate == 1
    assert row.is_control is False
    assert row.titer_mg_per_l == pytest.approx(100.0)
    assert row.passed_filter is True


def test_read_titer_rows_refuses_two_sheets_that_disagree_on_a_titer(
    tmp_path: Path,
) -> None:
    """The two released exports are one measurement; a mismatch stops the build."""
    path = tmp_path / "titer.xlsx"
    _write_titer_workbook(path, 101.0)
    with pytest.raises(RuntimeError, match="disagree at row 0"):
        c25.read_titer_rows(str(path))


def test_read_titer_rows_refuses_a_line_name_with_no_replicate_suffix(
    tmp_path: Path,
) -> None:
    """Without ``-R<n>`` a row cannot be assigned to a replicate."""
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = c25.SHEET_TITER
    sheet.append(
        ["Line Name", "cycle", "is_control", "isoprenoli titer (mg/L)", "pass filter?"]
    )
    sheet.append(["PP_0815", 0, "False", 100.0, "True"])
    alt = book.create_sheet(c25.SHEET_TITER_ALT)
    alt.append(["Line Name", "cycle", "is_control", "isoprenol (mg/L)", "category"])
    alt.append(["PP_0815", 0, "False", 100.0, "other"])
    book.save(tmp_path / "t.xlsx")
    with pytest.raises(RuntimeError, match="no -R<n> replicate suffix"):
        c25.read_titer_rows(str(tmp_path / "t.xlsx"))


def test_a_sheet_the_workbook_does_not_carry_is_refused(tmp_path: Path) -> None:
    """A renamed sheet means the pinned workbook is not the one this loader reads."""
    book = openpyxl.Workbook()
    book.save(tmp_path / "empty.xlsx")
    with pytest.raises(RuntimeError, match=f"has no sheet {c25.SHEET_TITER!r}"):
        c25.read_titer_rows(str(tmp_path / "empty.xlsx"))


# --------------------------------------------------------------------------- #
# Data-gated: the real mirror, the real annotation, the built stores
# --------------------------------------------------------------------------- #
DATA_ROOT = os.environ.get("DATA_ROOT", "")
TITER_ROOT = osp.join(DATA_ROOT, "data/torchcell/isoprenol_titer_carruthers2025")
PROTEOME_ROOT = osp.join(DATA_ROOT, "data/torchcell/proteome_carruthers2025")
MIRROR_PRESENT = bool(DATA_ROOT) and osp.isfile(
    osp.join(DATA_ROOT, c25.RAW_DIR_REL, "manifest.json")
)
KT2440_PRESENT = bool(DATA_ROOT) and osp.isfile(
    osp.join(DATA_ROOT, "data/pputida/kt2440/genome/data.db")
)
BUILT = osp.isdir(osp.join(TITER_ROOT, "processed/lmdb")) and osp.isdir(
    osp.join(PROTEOME_ROOT, "processed/lmdb")
)

requires_mirror = pytest.mark.skipif(
    not MIRROR_PRESENT,
    reason="requires the Carruthers 2025 raw mirror under $DATA_ROOT",
)
requires_genome = pytest.mark.skipif(
    not KT2440_PRESENT, reason="requires the built KT2440 genome cache under $DATA_ROOT"
)
requires_built = pytest.mark.skipif(
    not BUILT, reason="requires both built Carruthers 2025 LMDBs under $DATA_ROOT"
)
#: The library mirror of this paper and of the paper its Supplementary Reference 1 defers
#: to. The L7 provenance chain is the only thing that reads the second one.
LIBRARY_DIR = osp.join(DATA_ROOT, "torchcell-library")
CARRUTHERS_LIBRARY_DIR = osp.join(LIBRARY_DIR, c25.CITATION_KEY)
YUNUS_LIBRARY_DIR = osp.join(LIBRARY_DIR, c25.YUNUS_CITATION_KEY)
DEFERRAL_PRESENT = (
    bool(DATA_ROOT)
    and osp.isfile(osp.join(CARRUTHERS_LIBRARY_DIR, "si/si5.xlsx"))
    and osp.isfile(osp.join(CARRUTHERS_LIBRARY_DIR, "si/si6.xlsx"))
    and osp.isfile(osp.join(YUNUS_LIBRARY_DIR, c25.YUNUS_SI1_DOCX))
    and osp.isfile(osp.join(YUNUS_LIBRARY_DIR, c25.YUNUS_PAPER_MD))
)
requires_deferral = pytest.mark.skipif(
    not DEFERRAL_PRESENT,
    reason=(
        "requires the Carruthers and Yunus library mirrors under "
        "$DATA_ROOT/torchcell-library"
    ),
)


def _oligo_table(path: str) -> dict[str, str]:
    """Name to sequence for every oligo row of a published workbook, verbatim."""
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    oligos: dict[str, str] = {}
    for sheet in workbook.worksheets:
        for row in sheet.iter_rows(values_only=True):
            cells = [str(c).strip() for c in row if c is not None and str(c).strip()]
            if not cells:
                continue
            for cell in cells[1:]:
                text = "".join(cell.split())
                if len(text) >= 10 and set(text.upper()) <= set("ACGT"):
                    oligos[cells[0]] = text.upper()
                    break
    workbook.close()
    return oligos


def _docx_paragraphs(path: str) -> list[str]:
    """Every paragraph of a .docx, in order.

    The Yunus supplement is a Word document, so it is NOT MinerU output: the authored
    text is read straight out of ``word/document.xml``, which loses nothing.
    """
    with zipfile.ZipFile(path) as archive:
        xml = archive.read("word/document.xml").decode("utf-8")
    text = re.sub(r"</w:p>", "\n", xml)
    text = re.sub(r"<[^>]+>", "", text)
    return [
        re.sub(r"\s+", " ", line).strip() for line in text.split("\n") if line.strip()
    ]


def _yunus_linker_oligos(paragraphs: list[str]) -> dict[str, str]:
    """The six prefix/suffix linker pairs: name paragraph then sequence paragraph."""
    oligos: dict[str, str] = {}
    for index, line in enumerate(paragraphs):
        if not re.fullmatch(r"[1-9][PS]_[LA]", line):
            continue
        for candidate in paragraphs[index + 1 : index + 4]:
            text = "".join(candidate.split())
            if len(text) >= 8 and set(text) <= set("ACGT"):
                oligos[line] = text
                break
    return oligos


def _revcomp(sequence: str) -> str:
    return sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1]


@pytest.mark.data
@requires_deferral
def test_the_l7_linker_decomposes_into_the_deferred_to_papers_linker_table() -> None:
    """Carruthers' L7 insert IS Yunus' linker 7, measured, and no other linker.

    Carruthers releases no plasmid sequence, so the only route to the linker parts is
    its own Supplementary Reference 1. The oligo workbook's ``Linker7_Insert_F`` tiles
    exactly as ``CAATTGAGG`` + ``7S_L`` + ``7P_A`` + ``GTCCGCTTATCG`` and its reverse
    complement as ``CGATAAGC`` + ``7P_L`` + ``7S_A`` + ``CGAGCCTCAATTG``. The 17
    flanking bases are the annealing sites of Carruthers' own flanking primers, so they
    are explained inside one paper rather than left over.
    """
    carruthers = _oligo_table(osp.join(CARRUTHERS_LIBRARY_DIR, "si/si5.xlsx"))
    yunus = _yunus_linker_oligos(
        _docx_paragraphs(osp.join(YUNUS_LIBRARY_DIR, c25.YUNUS_SI1_DOCX))
    )
    assert sorted(yunus) == [
        f"{number}{half}_{kind}"
        for number in (1, 2, 3, 5, 6, 7)
        for half in ("P", "S")
        for kind in ("A", "L")
    ]
    # Six pairs numbered 1, 2, 3, 5, 6, 7: the release has no linker 4.
    assert "4S_L" not in yunus and "4P_L" not in yunus
    for name, sequence in yunus.items():
        assert len(sequence) == (12 if name.endswith("_A") else 37)
    # Every adapter is the reverse complement of its long oligo's bases 4 to 16, which
    # is what leaves each half-linker its 4 nt 5' overhang.
    for number in (1, 2, 3, 5, 6, 7):
        for half, overhang in (("S", "CTCG"), ("P", "GGAC")):
            long_oligo = yunus[f"{number}{half}_L"]
            assert yunus[f"{number}{half}_A"] == _revcomp(long_oligo[4:16])
            assert long_oligo[:4] == overhang

    forward = carruthers["Linker7_Insert_F"]
    reverse = carruthers["Linker7_Insert_R"]
    assert len(forward) == len(reverse) == 70
    assert forward == _revcomp(reverse)
    assert forward[0:9] == "CAATTGAGG"
    assert forward[9:46] == yunus["7S_L"]
    assert forward[46:58] == yunus["7P_A"]
    assert forward[58:70] == "GTCCGCTTATCG"
    assert reverse[0:8] == "CGATAAGC"
    assert reverse[8:45] == yunus["7P_L"]
    assert reverse[45:57] == yunus["7S_A"]
    assert reverse[57:70] == "CGAGCCTCAATTG"

    # The union of all four linker-7 hits covers 53 of the 70 bases, span [9:62).
    covered: set[int] = set()
    for sequence in yunus.values():
        for probe in (sequence, _revcomp(sequence)):
            start = forward.find(probe)
            if start >= 0:
                covered |= set(range(start, start + len(probe)))
    assert len(covered) == 53
    assert min(covered) == 9 and max(covered) == 61

    # The 17 uncovered bases are the flanking primers' own annealing sites.
    assert carruthers["Linker7_F"].startswith(forward[54:70])
    assert _revcomp(carruthers["Linker7_R"][:17]) == forward[0:17]

    # The match is unique: only linker 7 is anywhere in the Carruthers oligo table.
    hits = {
        (yunus_name, carruthers_name)
        for yunus_name, yunus_seq in yunus.items()
        for carruthers_name, carruthers_seq in carruthers.items()
        for probe in (yunus_seq, _revcomp(yunus_seq))
        if probe in carruthers_seq
    }
    assert hits == {
        (f"7{half}_{kind}", f"Linker7_Insert_{strand}")
        for half, kind, strand in (
            ("S", "L", "F"),
            ("P", "A", "F"),
            ("P", "L", "F"),
            ("S", "A", "F"),
            ("S", "L", "R"),
            ("P", "A", "R"),
            ("P", "L", "R"),
            ("S", "A", "R"),
        )
    }
    assert not [name for name in carruthers if re.match(r"Linker(?!7)", name)]


@pytest.mark.data
@requires_deferral
def test_the_two_sources_disagree_on_exactly_one_plasmid_accession() -> None:
    """pIY989's accession, and nothing else the two plasmid tables share.

    229 Carruthers rows carry an accession, 475 Yunus rows do, 192 accessions are shared
    and exactly ONE is assigned to a different plasmid. The stored value stays
    Carruthers' own cell; both statements are recorded, neither is preferred.
    """
    workbook = openpyxl.load_workbook(
        osp.join(CARRUTHERS_LIBRARY_DIR, "si/si6.xlsx"), read_only=True, data_only=True
    )
    carruthers: dict[str, tuple[str, str]] = {}
    for sheet in workbook.worksheets:
        for row in sheet.iter_rows(values_only=True):
            cells = [("" if c is None else str(c).strip()) for c in row]
            if len(cells) >= 3 and re.fullmatch(r"JBx_\d+", cells[1]):
                carruthers[cells[0]] = (cells[1], cells[2])
    workbook.close()

    paragraphs = _docx_paragraphs(osp.join(YUNUS_LIBRARY_DIR, c25.YUNUS_SI1_DOCX))
    start = next(
        index
        for index, line in enumerate(paragraphs)
        if line.startswith("Supplementary Table S6")
    )
    yunus: dict[str, tuple[str, str]] = {}
    index = start + 4  # the table title plus its three header cells
    while index + 2 < len(paragraphs):
        name, description, accession = paragraphs[index : index + 3]
        if not re.fullmatch(r"JBx_\d+", accession):
            break
        yunus[name] = (accession, description)
        index += 3

    assert len(carruthers) == 229
    assert len(yunus) == 475
    yunus_by_accession = {acc: name for name, (acc, _) in yunus.items()}
    assert len(yunus_by_accession) == 475
    shared = [acc for acc, _ in carruthers.values() if acc in yunus_by_accession]
    assert len(shared) == 192

    clashes = {
        accession: (name, yunus_by_accession[accession])
        for name, (accession, _) in carruthers.items()
        if accession in yunus_by_accession and yunus_by_accession[accession] != name
    }
    assert clashes == {"JBx_249165": ("pIY989", "pIY993")}
    assert carruthers["pIY989"] == ("JBx_249165", c25._Q_PIY989)
    assert yunus["pIY989"] == ("JBx_249567", c25._Q_PIY989)
    assert yunus["pIY993"] == (
        "JBx_249165",
        "pJET-J23119-sfGFP-dCas9 handle and terminator",
    )
    # Both are recorded; the one the loader stores is Yunus', on the owner's
    # authorization, and the superseded released cell stays in the record.
    assert c25.DCAS9_VECTOR_ACCESSION_DISAGREEMENT.value == "JBx_249567"
    assert "JBx_249165" in str(c25.DCAS9_VECTOR_ACCESSION_DISAGREEMENT.note)
    assert c25.DCAS9_VECTOR_ACCESSION_CORRECTIONS == {
        ("pIY989", "JBx_249165"): "JBx_249567"
    }
    assert c25.DCAS9_VECTOR_ACCESSION_CORRECTION_SIGNOFF == (
        'owner, 2026-12-20: "anything proven wrong needs to be corrected. I do want to '
        'update."'
    )
    assert c25.DCAS9_VECTOR_ACCESSION_CORRECTION_SIGNOFF in str(
        c25.DCAS9_VECTOR_ACCESSION_DISAGREEMENT.note
    )
    paper = Path(osp.join(YUNUS_LIBRARY_DIR, c25.YUNUS_PAPER_MD)).read_text()
    assert c25.DCAS9_VECTOR_ACCESSION_DISAGREEMENT.quote in re.sub(r"\s+", " ", paper)
    assert c25.DCAS9_VECTOR_L7_PARTS.quote in re.sub(r"\s+", " ", "\n".join(paragraphs))


@pytest.fixture(scope="module")
def kt2440() -> Any:
    """The deposited KT2440 annotation, reopened read-only."""
    from torchcell.datasets.bacteria_common import bacterial_genome

    return bacterial_genome("pputida", "KT2440")


@pytest.mark.data
@requires_mirror
def test_the_mirror_manifest_records_the_digests_the_module_pins() -> None:
    """The retrieval record and the loader's pins are the same bytes.

    Three retrieval methods, one per how the bytes arrived: the four PMC objects by a
    re-runnable bucket command, the nine code-release files by a clone of a pinned
    commit, and the hand-retrieved files by hand, so those record ``manual_browser``
    and their own recipe instead. Two sources are manual for different reasons: Dryad
    serves scripts a proof-of-work challenge, and the JBEI registry answers an
    anonymous client with 403 on every part and sequence route.
    """
    manifest = c25.load_manifest()
    assert manifest.citation_key == c25.CITATION_KEY
    assert manifest.doi == c25.DOI
    assert c25.manifest_sha256(manifest, c25.SOURCE_DATA_REL) == c25.SOURCE_DATA_SHA256
    assert c25.manifest_sha256(manifest, c25.TARGETS_REL) == c25.TARGETS_SHA256
    assert c25.manifest_sha256(manifest, c25.PLASMIDS_REL) == c25.PLASMIDS_SHA256
    assert c25.manifest_sha256(manifest, c25.ARRAYS_REL) == c25.ARRAYS_SHA256
    manual = {relpath for relpath, _role, _sha in c25.dryad_deposits()}
    cloned = {relpath for relpath, _role, _sha in c25.CODE_RELEASE_FILES.values()}
    for record in manifest.files:
        assert record.retrieval is not None
        assert record.retrieval.sha256 == record.sha256
        if record.path in manual:
            assert record.retrieval.method.value == "manual_browser"
            assert record.retrieval.params["retrieval_command"] == (
                c25.DRYAD_MANUAL_RECIPE
            )
        elif record.path == c25.REGISTRY_PIY989_REL:
            assert record.retrieval.method.value == "manual_browser"
            assert record.retrieval.params["retrieval_command"] == (
                c25.REGISTRY_MANUAL_RECIPE
            )
            assert record.retrieval.params["licensing"] == c25.REGISTRY_LICENSE_SIGNOFF
        elif record.path in cloned:
            assert record.retrieval.method.value == "git_repository"
            assert record.retrieval.params["commit"] == c25.CODE_COMMIT
        else:
            assert record.retrieval.method.value == "pmc_cloud"
    for relpath, _role, expected in c25.dryad_deposits():
        assert c25.manifest_sha256(manifest, relpath) == expected


@pytest.mark.data
@requires_mirror
def test_the_mirror_enumerates_every_external_data_location() -> None:
    """Four deposited PMC objects, the Dryad deposit, and all seven PRIDE projects."""
    manifest = c25.load_manifest()
    sources = manifest.si_data_sources
    assert (
        sum(
            accession in " ".join(sources)
            for accession in c25.PRIDE_ACCESSIONS.values()
        )
        == 7
    )
    assert any(c25.DRYAD_DOI in source for source in sources)
    assert len(sources) == 14
    assert any("Anubis" in item for item in manifest.si_expected)
    assert any(c25.ARRAYS_FILENAME in source for source in sources)
    assert any(c25.PLASMIDS_FILENAME in source for source in sources)


@pytest.mark.data
@requires_genome
def test_the_chassis_background_types_eight_alleles_against_the_real_annotation(
    kt2440: Any,
) -> None:
    """Each allele's locus comes from the genome's resolution of the source's symbol."""
    background = c25.chassis_background(kt2440)
    assert background.name == "IY1449b"
    assert background.reference_strain == "KT2440"
    by_symbol = {allele.gene_name: allele for allele in background.alleles}
    assert by_symbol.keys() == {
        "phaA",
        "phaB",
        "mvaB",
        "hbdH",
        "ldhA",
        "zwfB",
        "gntZ",
        "liuC",
    }
    assert by_symbol["phaA"].systematic_gene_name == "PP_5003"
    assert by_symbol["phaB"].systematic_gene_name == "PP_5004"
    assert by_symbol["mvaB"].systematic_gene_name == "PP_3540"
    assert by_symbol["hbdH"].systematic_gene_name == "PP_3073"
    assert by_symbol["ldhA"].systematic_gene_name == "PP_1649"
    assert by_symbol["zwfB"].systematic_gene_name == "PP_4042"
    assert by_symbol["gntZ"].systematic_gene_name == "PP_4043"
    assert by_symbol["liuC"].systematic_gene_name == "PP_4066"
    for allele in background.alleles:
        assert allele.edit is AlleleEdit.full_deletion
        assert allele.functional is False
        assert allele.provenance


@pytest.mark.data
@requires_genome
def test_the_stated_span_contains_the_three_loci_it_names_and_not_the_bare_zwf(
    kt2440: Any,
) -> None:
    """What identifies the Methods' ``zwf`` as ``zwfB``: the span, measured.

    ``4,538,575 + 86,812`` covers PP_4042, PP_4043 and PP_4066 entirely, while the bare
    symbol ``zwf`` resolves to PP_5351 well outside it.
    """
    assert c25.SPAN_END == 4_625_386
    for tag in ("PP_4042", "PP_4043", "PP_4066"):
        locus = kt2440[tag]
        assert locus is not None
        assert c25.SPAN_START <= locus.start and locus.end <= c25.SPAN_END
    outside = kt2440.resolve_gene_name("zwf")
    assert outside.systematic_name == "PP_5351"
    bare = kt2440["PP_5351"]
    assert bare is not None
    assert bare.start > c25.SPAN_END
    background = c25.chassis_background(kt2440)
    spans = {a.gene_name: a.deleted_span for a in background.alleles}
    assert {name for name, span in spans.items() if span is not None} == {
        "zwfB",
        "gntZ",
        "liuC",
    }
    assert spans["zwfB"] is not None
    assert (spans["zwfB"].start, spans["zwfB"].end) == (c25.SPAN_START, c25.SPAN_END)


@pytest.mark.data
@requires_genome
def test_phac_carries_no_locus_of_this_assembly(kt2440: Any) -> None:
    """The documented gap in ``dphaABC``, asserted rather than asserted-in-prose."""
    for symbol in c25.CHASSIS_UNMAPPED_SYMBOLS:
        assert kt2440.resolve_gene_name(symbol).status.value == "retired"


@pytest.mark.data
@requires_genome
def test_the_reference_pins_the_genbank_assembly_and_survives_serialization(
    kt2440: Any,
) -> None:
    """The assembly pin is only real where the field is narrowed; here it is."""
    reference = c25.chassis_reference(kt2440)
    assert reference.species == "Pseudomonas putida"
    assert reference.strain == "IY1449b"
    assert reference.assembly_set == "pputida_KT2440_ASM756v2"
    assert reference.assembly_accession == "GCA_000007565.2"
    dumped = ProductTiterExperimentReference(
        dataset_name="probe",
        genome_reference=reference,
        environment_reference=c25.production_environment(),
        phenotype_reference=c25.titer_reference_phenotype([1.0, 2.0]),
    ).model_dump()
    assert dumped["genome_reference"]["assembly_accession"] == "GCA_000007565.2"
    assert dumped["genome_reference"]["background"]["name"] == "IY1449b"


@pytest.mark.data
@requires_mirror
@requires_genome
def test_every_guide_target_is_a_current_kt2440_locus_tag(kt2440: Any) -> None:
    """The reconciliation histogram the PR reports: 121 of 121 current, nothing kept."""
    from torchcell.datasets.bacteria_common import reconcile_locus_tags

    rows = c25.read_titer_rows(
        osp.join(DATA_ROOT, c25.RAW_DIR_REL, c25.SOURCE_DATA_REL)
    )
    tags = sorted(
        {
            tag
            for row in rows
            if not row.is_control
            for tag in c25.parse_construct(row.construct_name)[0]
        }
    )
    assert len(tags) == 121
    stored, report = reconcile_locus_tags(kt2440, pd.Series(tags), label="test")
    assert report.resolved_fraction == 1.0
    assert {status.value: n for status, n in report.status_histogram.items() if n} == {
        "current": 121
    }
    assert report.remapped == 0
    assert report.retired_kept == ()
    assert report.ambiguous_kept == {}
    assert report.outside_namespace == ()
    assert list(stored) == tags


@pytest.mark.data
@requires_mirror
def test_the_released_cultures_match_the_papers_own_control_and_strain_counts() -> None:
    """1,506 cultures; 18 DBTL0 controls and 12 per later cycle; 465 strains."""
    rows = c25.read_titer_rows(
        osp.join(DATA_ROOT, c25.RAW_DIR_REL, c25.SOURCE_DATA_REL)
    )
    assert len(rows) == 1506
    controls = [row for row in rows if row.is_control]
    assert len(controls) == 90
    per_cycle = {
        cycle: sum(1 for row in controls if row.cycle == cycle) for cycle in range(7)
    }
    assert per_cycle == {0: 18, 1: 12, 2: 12, 3: 12, 4: 12, 5: 12, 6: 12}
    strains: dict[tuple[str, int], int] = {}
    for row in rows:
        if row.is_control:
            continue
        key = (row.construct_name, row.cycle)
        strains[key] = strains.get(key, 0) + 1
    assert len(strains) == 465
    assert sorted(strains.values()) == [3] * 458 + [6] * 7


@pytest.mark.data
@requires_mirror
def test_the_released_array_table_splits_the_two_dcas9_vectors_by_cycle() -> None:
    """The real Supplementary Tables 3 and 4: 60 arrays per cycle, two vectors.

    Measured on sha256 ``ddf4badd...``: 360 built arrays, 60 in EACH of DBTL1-6
    (including DBTL2, which an earlier reading of this release said the table omitted),
    every row with its own JBEI accession, and the ``Vector`` cell constant inside a
    cycle -- ``pIY989`` for DBTL1-2 and ``DBTL3-6_Vector`` / ``JBx_273384`` for
    DBTL3-6. pIY989's released cell ``JBx_249165`` is the one accession this loader
    corrects, to ``JBx_249567``, and both are carried.
    """
    root = c25.raw_mirror_dir(DATA_ROOT)
    arrays = c25.read_array_rows(str(root / c25.ARRAYS_REL))
    plasmids = c25.read_plasmid_rows(str(root / c25.PLASMIDS_REL))
    assert len(arrays) == 360
    assert Counter(row.cycle for row in arrays) == dict.fromkeys(range(1, 7), 60)
    assert len({row.accession for row in arrays}) == 360
    by_cycle_vector = Counter((row.cycle, row.vector) for row in arrays)
    assert by_cycle_vector == {
        (1, "pIY989"): 60,
        (2, "pIY989"): 60,
        (3, "DBTL3-6_Vector"): 60,
        (4, "DBTL3-6_Vector"): 60,
        (5, "DBTL3-6_Vector"): 60,
        (6, "DBTL3-6_Vector"): 60,
    }
    vectors = c25.dcas9_vectors_by_cycle(arrays, plasmids)
    assert {
        cycle: (vector.name, vector.accession) for cycle, vector in vectors.items()
    } == {
        1: ("pIY989", "JBx_249567"),
        2: ("pIY989", "JBx_249567"),
        3: ("DBTL3-6_Vector", "JBx_273384"),
        4: ("DBTL3-6_Vector", "JBx_273384"),
        5: ("DBTL3-6_Vector", "JBx_273384"),
        6: ("DBTL3-6_Vector", "JBx_273384"),
    }
    # What Supplementary Table 3 prints, read back from the pinned workbook.
    assert {cycle: vector.released_accession for cycle, vector in vectors.items()} == {
        1: "JBx_249165",
        2: "JBx_249165",
        **dict.fromkeys(range(3, 7), "JBx_273384"),
    }
    assert {row.accession for row in plasmids if row.name == "pIY989"} == {"JBx_249165"}
    assert vectors[1].description == c25._Q_PIY989
    assert vectors[6].description == c25._Q_DBTL3_6_VECTOR


@pytest.mark.data
@requires_built
def test_the_built_titer_store_names_each_cultures_dcas9_vector() -> None:
    """Every stored CRISPRi culture carries its cycle's released vector, or none.

    The DBTL0 cultures and the four panels' knockdowns carry no vector, because no
    released cell states one for them; the DBTL1-2 cultures carry pIY989 and the DBTL3-6
    cultures the repaired vector. The counts are the released per-cycle culture counts.
    """
    from torchcell.verification.runners import load_records

    records = load_records(TITER_ROOT)
    pairs: Counter[tuple[str | None, str | None]] = Counter()
    for record in records:
        for perturbation in record["experiment"]["genotype"]["perturbations"]:
            if perturbation["perturbation_type"] != "crispr_interference":
                continue
            pairs[
                (
                    perturbation["crispr"]["effector_vector_name"],
                    perturbation["crispr"]["effector_vector_accession"],
                )
            ] += 1
    assert set(pairs) == {
        (None, None),
        ("pIY989", "JBx_249567"),
        ("DBTL3-6_Vector", "JBx_273384"),
    }
    result = c25._l4_titer_dcas9_vector_vs_released_table(records, DATA_ROOT)
    assert result.passed, result.message
    # The verdict states the correction rather than hiding it.
    assert result.details["accession_corrections_applied"] == [
        ["pIY989", "JBx_249165", "JBx_249567"]
    ]
    assert "released JBx_249165 (superseded), stored JBx_249567" in result.message
    assert c25.DCAS9_VECTOR_ACCESSION_CORRECTION_SIGNOFF in result.message


@pytest.mark.data
@requires_built
def test_the_built_titer_store_has_one_record_per_culture_and_passes_l0_to_l4() -> None:
    """L0 schema, L1 count + the 472 reconciliation + the replicate keys, L2 fidelity
    and the SE identity, L3 unit, pathway and replicate-group pins, L4 against the
    released sheets and Supplementary Data 1.
    """
    from torchcell.verification.runners import load_records

    report = c25.titer_report(load_records(TITER_ROOT), DATA_ROOT)
    assert report.passed, [
        (r.level, r.name, r.message) for r in report.results if not r.passed
    ]
    assert report.levels_covered == {Level.L0, Level.L1, Level.L2, Level.L3, Level.L4}


@pytest.mark.data
@requires_built
def test_the_built_proteome_store_has_one_record_per_replicate_and_passes_l0_to_l4() -> (
    None
):
    """The protein family's own five levels over the PP_0815 off-target panel."""
    from torchcell.verification.runners import load_records

    report = c25.proteome_report(load_records(PROTEOME_ROOT), DATA_ROOT)
    assert report.passed, [
        (r.level, r.name, r.message) for r in report.results if not r.passed
    ]
    assert report.levels_covered == {Level.L0, Level.L1, Level.L2, Level.L3, Level.L4}


@pytest.mark.data
@requires_built
def test_the_titer_build_accounting_drops_no_released_culture() -> None:
    """Every released non-control culture is in a record, the induced ones included.

    Measured on the pinned workbook: 1,416 campaign cultures plus the four panels' 145
    non-control cultures, of which 36 are the induced overexpression cultures the code
    release's stated inducer unit made storable (#1200 item 3).
    """
    accounting = c25.BuildAccounting.model_validate_json(
        Path(osp.join(TITER_ROOT, "preprocess/build_accounting.json")).read_text()
    )
    accounting.check()
    assert accounting.source_rows == 1506
    assert accounting.control_rows == 90
    assert accounting.candidate_records == 1561
    assert accounting.kept_records == c25.EXPECTED_TITER_RECORDS == 1561
    assert accounting.dropped_records == 0
    assert accounting.rules == []


@pytest.mark.data
@requires_built
def test_the_proteome_build_accounting_drops_keys_and_no_replicate() -> None:
    """77 of 1,501 protein keys are dropped, and no sample-replicate is."""
    accounting = c25.BuildAccounting.model_validate_json(
        Path(osp.join(PROTEOME_ROOT, "preprocess/build_accounting.json")).read_text()
    )
    accounting.check()
    assert accounting.kept_records == c25.EXPECTED_PROTEOME_RECORDS == 99
    assert accounting.dropped_records == 0
    dropped = pd.read_csv(
        osp.join(PROTEOME_ROOT, "preprocess/dropped_protein_keys.csv")
    )
    assert len(dropped) == 77
    assert set(dropped["reason"]) == {
        "merged_accessions",
        "not_a_locus_of_the_pinned_assembly",
    }
    merged = set(dropped.loc[dropped["reason"] == "merged_accessions", "protein_key"])
    assert merged == {"Apha", "Asd"}


@pytest.mark.data
@requires_built
def test_the_build_manifests_name_this_loader_module() -> None:
    """The freshness gate reads exactly these files."""
    for root, cls in (
        (TITER_ROOT, "IsoprenolTiterCarruthers2025Dataset"),
        (PROTEOME_ROOT, "ProteomeCarruthers2025Dataset"),
    ):
        manifest = json.loads(
            Path(osp.join(root, "preprocess/build_manifest.json")).read_text()
        )
        assert manifest["loader_class"] == cls
        assert manifest["loader_module"] == "torchcell.datasets.pputida.carruthers2025"
        assert manifest["closure"]


# --------------------------------------------------------------------------- #
# The L0-L4 batteries moved INTO the loader module (``c25.titer_report`` and
# ``c25.proteome_report``), so ``run_product_titer`` and
# ``run_bacterial_protein_abundance`` run them from ``run_all``. What stays here is
# the data-gated assertion that they pass on the real stores; regenerate the note's
# table with ``python -m torchcell.verification.runners``.
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Hermetic end to end: a synthetic KT2440 assembly, a synthetic raw mirror, and
# both loaders built under tmp_path. No network, no $DATA_ROOT.
#
# The real tier cannot be used on a CI runner, so the real KT2440 class is built
# over a 600 nt synthetic replicon carrying the eighteen loci these two loaders
# need: the eight chassis symbols the background types, the guide targets, and a
# locus whose symbol is ``apha`` so the merged-key drop has something to resolve.
# ``phaC`` is deliberately absent, which is what the chassis builder asserts.
# --------------------------------------------------------------------------- #
LOCUS_SPECS: tuple[tuple[str, str | None], ...] = (
    ("PP_3073", "hbdH"),
    ("PP_1649", "ldhA"),
    ("PP_3540", "mvaB"),
    ("PP_4042", "zwfB"),
    ("PP_4043", "gntZ"),
    ("PP_4066", "liuC"),
    ("PP_5003", "phaA"),
    ("PP_5004", "phaB"),
    ("PP_0368", None),
    ("PP_0378", None),
    ("PP_0528", None),
    ("PP_0812", None),
    ("PP_0813", None),
    ("PP_0814", None),
    ("PP_0815", None),
    ("PP_0977", None),
    ("PP_1593", None),
    ("PP_2664", None),
    ("PP_3379", None),
    ("PP_5313", None),
    ("PP_5424", "apha"),
    # The overexpression panel's two operons. PP_2208 is annotated phnX and PP_2209
    # phnW, as the pinned assembly annotates them, so the fixture reproduces the one
    # crosswalk the Source Data's own Protein.Description column contradicts.
    ("PP_2208", "phnX"),
    ("PP_2209", "phnW"),
    ("PP_2791", None),
    ("PP_2792", None),
    ("PP_2793", None),
    ("PP_2794", None),
)
#: The loci the overexpression panel quantifies, and the KEYS the released sheet files
#: them under. They are excluded from :data:`PROTEOME_TAGS` so no literal ``PP_`` key
#: collides with the symbol or locus-tag layer that reaches the same locus.
OVEREXPRESSION_LOCI: tuple[str, ...] = (
    "PP_2208",
    "PP_2209",
    "PP_2791",
    "PP_2792",
    "PP_2793",
    "PP_2794",
)
OVEREXPRESSION_KEYS: tuple[str, ...] = (
    "Phnw",
    "Phnx",
    "Pp_2791",
    "Pp_2792",
    "Pp_2793",
    "Pp_2794",
)
#: What the released ``Supplementary Figure 12ac`` puts in ``Protein.Description`` for
#: the two Phn keys: the locus tag, and the WRONG one of the pair.
OVEREXPRESSION_KEY_DESCRIPTIONS: dict[str, str] = {"Phnw": "PP_2208", "Phnx": "PP_2209"}
#: The keys the synthetic proteome sheet uses as locus tags; ``PP_5424`` is reached
#: only through the symbol ``Apha`` and the overexpression loci only through their own
#: keys, so none of them ever collides.
PROTEOME_TAGS: tuple[str, ...] = tuple(
    tag for tag, _ in LOCUS_SPECS if tag != "PP_5424" and tag not in OVEREXPRESSION_LOCI
)
#: One key no layer resolves and one the sheet files under two accessions.
PROTEOME_UNRESOLVED = "Krt1"
PROTEOME_MERGED = "Apha"
#: Single-guide DBTL0 constructs, which the two per-target oracles join against.
SINGLE_GUIDE_TARGETS: tuple[str, ...] = (
    "PP_0368",
    "PP_0378",
    "PP_0812",
    "PP_0815",
    "PP_0977",
)
#: The DBTL0 construct with six replicates rather than three.
SIX_REPLICATE_CONSTRUCT = "PP_4042"
#: The DBTL0 construct carrying a non-targeting filler guide.
FILLER_CONSTRUCT = "PP_3073_NT1"
#: Multi-guide constructs, one per later cycle.
COMBINATION_CONSTRUCTS: dict[int, tuple[str, ...]] = {
    1: ("PP_0815_PP_0812", "PP_0368_PP_0815"),
    2: ("PP_0378_PP_0815", "PP_0528_PP_0815"),
    3: ("PP_0812_PP_0977",),
    4: ("PP_0368_PP_0378_PP_0815",),
    5: ("PP_1593_PP_2664",),
    6: ("PP_3379_PP_5313_PP_0815",),
}
#: The proteome samples the synthetic sheet carries: the reference, the positive
#: control, and two off-target samples (one with a plate suffix).
PROTEOME_SAMPLES: tuple[str, ...] = (
    c25.PROTEOME_REFERENCE_SAMPLE,
    c25.PROTEOME_TARGET_SAMPLE,
    "JBEI_OTS_PP_0378_48hr",
    "JBEI_OTS_PP_0977_1_P4_48hr",
)
#: The KO backgrounds of the synthetic ``Figure 6a``: one single-gene deletion with a
#: CRISPRi analogue in ``Figure 4b``, and the one multi-gene designation whose Target
#: sgRNA only the Results text names.
KO_PANEL_BACKGROUNDS: tuple[str, ...] = ("PP_0815", "PP_0812-15")
#: The synthetic ``Supplementary Figure 13d`` off-target samples; ``PP_0977`` appears
#: twice as a repeated culture, so the panel screens two distinct genes.
OFFTARGET_SAMPLES: tuple[str, ...] = ("PP_0378", "PP_0977_1", "PP_0977_2")
OFFTARGET_DISTINCT_TARGETS = 2
#: The ``Figure 6d`` line the Results sentence prints a titer for, and its cultures.
KO_ARRAY_PROSE_LINE = "PP_0368_PP_0812-15_KO with PP_0528_PP_0815"
KO_ARRAY_PROSE_TITERS: tuple[float, ...] = (980.0, 981.0, 982.0)
#: What the four synthetic panels build, in released GROUPS: 2 Figure 6a + 3 Figure 6d +
#: 1 off-target Target + its off-target samples + the two overexpression labels at each
#: of the seven released inducer levels.
SYNTHETIC_PANEL_TITER_GROUPS = (
    2 + 3 + 1 + len(OFFTARGET_SAMPLES) + 2 * len(c25.OVEREXPRESSION_LEVELS)
)
#: And in CULTURES, which is the record unit (#776): every synthetic panel group is a
#: triplicate.
SYNTHETIC_PANEL_TITER_RECORDS = SYNTHETIC_PANEL_TITER_GROUPS * 3
#: The synthetic ``Figure 5b`` contrast columns: every single-guide DBTL0 construct, so
#: the released-strain join the fold-change loader asserts holds on the miniature too.
FOLD_CHANGE_CONTRASTS: tuple[str, ...] = SINGLE_GUIDE_TARGETS
#: The synthetic ``Figure 6b`` columns with no sourced denominator, and why. The real
#: sheet releases eight; the miniature releases two, one of each kind the ledger has.
FOLD_CHANGE_UNSOURCED: dict[str, str] = {
    "Control": "the sheet's own label for a column no mirrored statement describes",
    "PP_0812_15": "a Figure 6a KO-background label no statement names as a contrast",
}
#: The protein keys both fold-change sheets carry: three loci plus the one key no layer
#: resolves, which must be dropped from every record's map and ledgered.
FOLD_CHANGE_KEYS: tuple[str, ...] = (*PROTEOME_TAGS[:3], PROTEOME_UNRESOLVED)
#: The synthetic ``Supplementary Figure 10`` columns and keys: refused as a sheet, so
#: only its shape, density and key form are read.
BEST_ARRAY_HEATMAP_STRAINS: tuple[str, ...] = ("PP_0368_PP_0815", "PP_0528_PP_0815")
BEST_ARRAY_HEATMAP_KEYS: tuple[str, ...] = ("PP_2793", "AcsA1", "ValS")
#: 5 Figure 5b contrasts + the 2 Figure 6b contrasts the Fig. 6 caption names.
SYNTHETIC_FOLD_CHANGE_RECORDS = len(FOLD_CHANGE_CONTRASTS) + len(
    c25.KO_FOLD_CHANGE_CONTRASTS
)

ASSEMBLY_REPORT = """# Assembly name:  ASM756v2
# Organism name:  Pseudomonas putida KT2440 (g-proteobacteria)
# Infraspecific name:  strain=KT2440
# Taxid:          160488
# GenBank assembly accession: GCA_000007565.2
# RefSeq assembly accession: GCF_000007565.2
# RefSeq assembly and GenBank assemblies identical: yes
#
## Assembly-Units:
AE015451.2\tassembled-molecule\tna\tChromosome\tAE015451.2\t=\tNC_002947.4
"""
ASSEMBLY_REPORT_MEMBER = "GCA_000007565.2_ASM756v2_assembly_report.txt"


def _synthetic_loci() -> list[Any]:
    """One :class:`SyntheticLocus` per :data:`LOCUS_SPECS` entry, laid end to end."""
    from tests.torchcell.sequence.genome._bacterial_fixtures import SyntheticLocus

    loci = []
    cursor = 1
    for index, (tag, symbol) in enumerate(LOCUS_SPECS):
        start, end = cursor, cursor + 11
        cursor = end + 3
        loci.append(
            SyntheticLocus(
                tag=tag,
                parts=((start, end),),
                strand="+" if index % 2 == 0 else "-",
                symbol=symbol,
                product=f"synthetic product {tag}",
                protein_id=f"AAN{index:05d}.1",
                protein="MKV",
            )
        )
    return loci


@pytest.fixture
def synthetic_kt2440(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The real KT2440 class over a synthetic assembly, with the network refused."""
    import tests.torchcell.sequence.genome._bacterial_fixtures as fixtures
    from torchcell.sequence.genome.pputida.kt2440 import (
        KT2440_ASSEMBLY,
        PPutidaKT2440Genome,
    )

    monkeypatch.setattr(fixtures, "SEQUENCE", fixtures.SEQUENCE * 6)
    files = fixtures.write_assembly(
        tmp_path / "tier",
        KT2440_ASSEMBLY,
        _synthetic_loci(),
        [fixtures.gaf_row("hbdH", f"hbdH|{PROTEOME_TAGS[0]}", "GO:0000001")],
    )
    fixtures.forbid_network(monkeypatch)
    fixtures.serve_tier(monkeypatch, files)
    report = tmp_path / "tier" / ASSEMBLY_REPORT_MEMBER
    report.write_text(ASSEMBLY_REPORT)

    def serve_report(assembly_set: str, filename: str, **_: Any) -> str:
        if filename != ASSEMBLY_REPORT_MEMBER:
            raise FileNotFoundError(f"{assembly_set}/{filename} is not in the fixture")
        return str(report)

    import torchcell.datasets.bacteria_common as bacteria_common

    monkeypatch.setattr(bacteria_common, "resolve", serve_report)
    root = tmp_path / "kt2440"
    root.mkdir()
    return PPutidaKT2440Genome(genome_root=str(root), overwrite=False)


def _titer_rows() -> list[tuple[str, int, str, float, str]]:
    """The synthetic ``Figure 4b`` rows: 90 controls plus the strains above."""
    rows: list[tuple[str, int, str, float, str]] = []
    base = 150.0
    for cycle in range(7):
        n = 18 if cycle == 0 else 12
        for replicate in range(1, n + 1):
            rows.append(
                (
                    f"Control-R{replicate}",
                    cycle,
                    "True",
                    base + cycle + replicate * 0.25,
                    "True",
                )
            )
    offset = 200.0
    for index, tag in enumerate(SINGLE_GUIDE_TARGETS):
        for replicate in (1, 2, 3):
            rows.append(
                (
                    f"{tag}-R{replicate}",
                    0,
                    "False",
                    offset + index * 10 + replicate * 1.5,
                    "True" if index % 2 == 0 else "False",
                )
            )
    for replicate in range(1, 7):
        rows.append(
            (
                f"{SIX_REPLICATE_CONSTRUCT}-R{replicate}",
                0,
                "False",
                300.0 + replicate,
                "True",
            )
        )
    for replicate in (1, 2, 3):
        rows.append(
            (f"{FILLER_CONSTRUCT}-R{replicate}", 0, "False", 255.0 + replicate, "False")
        )
    value = 400.0
    for cycle, constructs in COMBINATION_CONSTRUCTS.items():
        for construct in constructs:
            for replicate in (1, 2, 3):
                value += 1.25
                rows.append(
                    (f"{construct}-R{replicate}", cycle, "False", value, "True")
                )
    return rows


#: How many built arrays the miniature Supplementary Table 4 carries per cycle. Two,
#: because the synthetic campaign measures one or two constructs per cycle and the
#: released table also lists arrays that were built and never measured.
SYNTHETIC_ARRAYS_PER_CYCLE = 2


def _synthetic_mirror_arrays() -> list[tuple[str, str, int, int, int, str]]:
    """A miniature Supplementary Table 4 over the synthetic campaign's own constructs."""
    rows: list[tuple[str, str, int, int, int, str]] = []
    for cycle in c25.ARRAY_CYCLES:
        constructs = [
            *COMBINATION_CONSTRUCTS[cycle],
            *(f"PP_9{cycle}{index:02d}" for index in range(SYNTHETIC_ARRAYS_PER_CYCLE)),
        ][:SYNTHETIC_ARRAYS_PER_CYCLE]
        vector = "pIY989" if cycle <= 2 else "DBTL3-6_Vector"
        for index, construct in enumerate(constructs, start=1):
            rows.append(
                (
                    construct,
                    f"JBx_26{cycle}{index:03d}",
                    cycle,
                    index,
                    len(construct.split("_PP_")),
                    vector,
                )
            )
    return rows


def _synthetic_titer_groups() -> dict[tuple[str, int], int]:
    """``(construct, cycle) -> culture count`` of the synthetic ``Figure 4b`` strains."""
    groups: dict[tuple[str, int], int] = {}
    for line, cycle, is_control, _titer, _passed in _titer_rows():
        if is_control == "True":
            continue
        match = c25.REPLICATE_RE.match(line)
        assert match is not None
        key = (match.group("base"), cycle)
        groups[key] = groups.get(key, 0) + 1
    return groups


def _synthetic_group_sizes(dataset: Any, *, campaign: bool | None) -> dict[int, int]:
    """The built store's per-genotype replicate-group histogram.

    ``campaign`` selects the campaign half (True), the panel half (False) or every
    record (None), matching the three pinned histograms the module carries.
    """
    from collections import Counter as _Counter

    records = [dataset[index] for index in range(len(dataset))]
    dumped = [
        {
            "experiment": (
                record["experiment"]
                if isinstance(record["experiment"], dict)
                else record["experiment"].model_dump()
            )
        }
        for record in records
    ]
    if campaign is not None:
        dumped = [
            record for record in dumped if c25._is_campaign_record(record) is campaign
        ]
    groups = _Counter(c25._genotype_signature(record) for record in dumped)
    return dict(_Counter(groups.values()))


def _synthetic_duplicated_keys(dataset: Any) -> int:
    """``(genotype, replicate_id)`` keys the built store carries more than once."""
    from collections import Counter as _Counter

    keys: _Counter[tuple[Any, ...]] = _Counter()
    for index in range(len(dataset)):
        experiment = dataset[index]["experiment"]
        record = {
            "experiment": (
                experiment if isinstance(experiment, dict) else experiment.model_dump()
            )
        }
        keys[
            (
                c25._genotype_signature(record),
                record["experiment"]["phenotype"]["replicate_id"],
            )
        ] += 1
    return sum(1 for count in keys.values() if count > 1)


def _synthetic_campaign_cultures() -> int:
    """Non-control cultures the synthetic Dryad matrix carries."""
    return sum(
        1
        for construct, _cycle, _replicate, _titer in _campaign_cultures()
        if not construct.startswith(c25.KO_ARRAY_CONTROL_LINE)
    )


def _synthetic_campaign_control_cultures() -> int:
    """Control cultures the synthetic Dryad matrix carries."""
    return sum(
        1
        for construct, _cycle, _replicate, _titer in _campaign_cultures()
        if construct.startswith(c25.KO_ARRAY_CONTROL_LINE)
    )


def _target_means(rows: list[tuple[str, int, str, float, str]]) -> dict[str, float]:
    """Per DBTL0 construct, the mean over its replicates (the oracles' own number)."""
    groups: dict[str, list[float]] = {}
    for line, cycle, is_control, titer, _ in rows:
        if cycle != 0 or is_control == "True":
            continue
        base = c25.REPLICATE_RE.match(line)
        assert base is not None
        groups.setdefault(base.group("base"), []).append(titer)
    return {name: sum(v) / len(v) for name, v in groups.items()}


def _write_source_data(path: Path) -> None:
    """A Source Data workbook in the released shape, small enough to read by eye."""
    rows = _titer_rows()
    means = _target_means(rows)
    book = openpyxl.Workbook()

    titer = book.active
    titer.title = c25.SHEET_TITER
    titer.append(
        ["Line Name", "cycle", "is_control", "isoprenoli titer (mg/L)", "pass filter?"]
    )
    alt = book.create_sheet(c25.SHEET_TITER_ALT)
    alt.append(["Line Name", "cycle", "is_control", "isoprenol (mg/L)", "category"])
    for line, cycle, is_control, value, passed in rows:
        titer.append([line, cycle, is_control, value, passed])
        alt.append(
            [
                line,
                cycle,
                is_control,
                value,
                "control" if is_control == "True" else "other",
            ]
        )

    figure3a = book.create_sheet(c25.SHEET_TARGET_MEANS)
    figure3a.append(
        ["Strain", "Target", "cog_base_function", "Isoprenol mean", "Target:Control"]
    )
    for name, mean in sorted(means.items()):
        figure3a.append([f"IY{name}", name, "Energy production", mean, 0.5])

    controls = book.create_sheet(c25.SHEET_CONTROLS)
    controls.append(["Line Name", "Cycle", "Titer"])
    for line, cycle, is_control, value, _ in rows:
        if is_control == "True":
            controls.append([line, f"DBTL-{cycle}", value])

    proteome = book.create_sheet(c25.SHEET_PROTEOME)
    proteome.append(
        [
            "Protein.Group",
            "Protein.Names",
            "Protein",
            "Protein.Description",
            "Sample",
            "Replicate",
            "Top_3pep_counts_mean",
            "%_of protein_abundance_Top3-method",
            "log10_%_abundance",
        ]
    )
    keys: list[tuple[str, tuple[str, ...]]] = [
        (tag, (f"Q{tag}",)) for tag in PROTEOME_TAGS
    ]
    # The overexpression panel's keys are in BOTH matrices, as they are in the release:
    # the loader refuses a key one sheet carries and the other does not, so the two
    # panels can never key one protein two ways.
    keys.extend((key, (f"Q{key}",)) for key in OVEREXPRESSION_KEYS)
    keys.append((PROTEOME_UNRESOLVED, ("P04264",)))
    keys.append((PROTEOME_MERGED, ("P0AE22", "Q88C43")))
    for sample_index, sample in enumerate(PROTEOME_SAMPLES):
        for key_index, (key, accessions) in enumerate(keys):
            for accession in accessions:
                for replicate_index, replicate in enumerate(("R1", "R2", "R3")):
                    signal = (
                        0.0
                        if key_index == 0
                        else 1000.0 * (sample_index + 1)
                        + key_index * 10
                        + replicate_index
                    )
                    proteome.append(
                        [
                            accession,
                            f"{accession}_PSEPK",
                            key,
                            f"synthetic {key}",
                            sample,
                            replicate,
                            signal,
                            1e-05,
                            -5,
                        ]
                    )

    _write_source_data_panels(book, rows)
    _write_source_data_fold_change(book)
    book.save(path)


def _figure_4b_values(
    rows: list[tuple[str, int, str, float, str]], base: str, cycle: int
) -> list[float]:
    """The synthetic ``Figure 4b`` titers of one construct in one cycle."""
    out = [
        titer
        for line, row_cycle, _, titer, _ in rows
        if row_cycle == cycle
        and (match := c25.REPLICATE_RE.match(line)) is not None
        and match.group("base") == base
    ]
    assert out, f"{base} has no cycle {cycle} rows in the synthetic Figure 4b"
    return out


def _write_source_data_fold_change(book: Any) -> None:
    """The two released fold-change sheets, the pointer sheet and the refused heatmap.

    Written in the released shape, not its size: ragged value/p-value pairs, a
    ``Figure 6b`` orphan row that carries only a ``primary_name``, the one cell that
    sources the single-guide denominator, and a dense heatmap with no p-value column.
    """
    single = book.create_sheet(c25.SHEET_FOLD_CHANGE)
    header: list[Any] = ["Locus Name", "Primary Name"]
    for contrast in FOLD_CHANGE_CONTRASTS:
        header += [f"{contrast}_log2_FC", f"{contrast}_log10_pval"]
    single.append(header)
    for key_index, key in enumerate(FOLD_CHANGE_KEYS):
        row: list[Any] = [key, None]
        for contrast_index in range(len(FOLD_CHANGE_CONTRASTS)):
            # every contrast tests the first key and only some of the others, which is
            # what makes the stored maps ragged by release rather than by this loader
            if key_index == 0 or contrast_index <= key_index:
                row += [0.5 + key_index + contrast_index, 2.0 + contrast_index * 0.5]
            else:
                row += [None, None]
        single.append(row)

    ko = book.create_sheet(c25.SHEET_KO_FOLD_CHANGE)
    ko_contrasts = (*c25.KO_FOLD_CHANGE_CONTRASTS, *FOLD_CHANGE_UNSOURCED)
    ko_header: list[Any] = ["Locus Name", "primary_name"]
    for contrast in ko_contrasts:
        ko_header += [f"{contrast}_log2_FC", f"{contrast}_log10_pval"]
    ko.append(ko_header)
    ko.append([None, "aspS", *([None] * (len(ko_contrasts) * 2))])
    for key_index, key in enumerate(FOLD_CHANGE_KEYS):
        row = [key, None]
        for contrast_index in range(len(ko_contrasts)):
            row += [-1.0 - key_index - contrast_index, 3.0 + contrast_index * 0.25]
        ko.append(row)

    pointer = book.create_sheet(c25.SHEET_FOLD_CHANGE_POINTER)
    pointer.append([c25.FOLD_CHANGE_POINTER_CELL])

    heatmap = book.create_sheet(c25.SHEET_BEST_ARRAY_HEATMAP)
    heatmap.append(["POI", *BEST_ARRAY_HEATMAP_STRAINS])
    for key_index, key in enumerate(BEST_ARRAY_HEATMAP_KEYS):
        heatmap.append(
            [
                key,
                *(
                    -1.0 + key_index - strain_index
                    for strain_index in range(len(BEST_ARRAY_HEATMAP_STRAINS))
                ),
            ]
        )


def _write_source_data_panels(
    book: Any, rows: list[tuple[str, int, str, float, str]]
) -> None:
    """The four unstored titer panels and the overexpression proteome, in released shape.

    Every arm the loader reads as a re-export carries a verbatim ``Figure 4b`` titer and
    every arm it reads as new carries a value no other sheet holds, so the partition
    proof is exercised in both directions. The ``PP_0815`` arms are wired so the two
    documented duplications are reproduced: the non-targeting triplicate is identical
    across the two sheets and the targeting triplicates share exactly one value.
    """
    ko_panel = book.create_sheet(c25.SHEET_KO_PANEL)
    ko_alt = book.create_sheet(c25.SHEET_KO_PANEL_ALT)
    panel_rows: list[list[Any]] = [["Strain", "Type", "Titer"]]
    crispri = _figure_4b_values(rows, "PP_0815", 0)
    target = {"PP_0815": [900.0, 901.0, 902.0], "PP_0812-15": [910.0, 911.0, 912.0]}
    non_target = {"PP_0815": [920.0, 921.0, 922.0], "PP_0812-15": [930.0, 931.0, 932.0]}
    for value in crispri:
        panel_rows.append(["PP_0815", c25.ARM_CRISPRI, value])
    for background in KO_PANEL_BACKGROUNDS:
        for value in target[background]:
            panel_rows.append([background, c25.ARM_KO_TARGET, value])
        for value in non_target[background]:
            panel_rows.append([background, c25.ARM_KO_NONTARGET, value])
    for row in panel_rows:
        ko_panel.append(row)
        ko_alt.append(row)

    arrays = book.create_sheet(c25.SHEET_KO_ARRAYS)
    arrays.append(["Line Name", "Type", "Replicate", "Isoprenol"])
    control_cycle = _figure_4b_values(rows, "Control", c25.KO_ARRAY_CONTROL_CYCLE)[:3]
    for index, value in enumerate(control_cycle, start=1):
        arrays.append([c25.KO_ARRAY_CONTROL_LINE, c25.ARM_CRISPRI, f"R{index}", value])
    reexported_array = COMBINATION_CONSTRUCTS[1][1]
    for index, value in enumerate(_figure_4b_values(rows, reexported_array, 1), 1):
        arrays.append([reexported_array, c25.ARM_CRISPRI, f"R{index}", value])
    for index, value in enumerate((940.0, 941.0, 942.0), start=1):
        arrays.append(["PP_0812-15_KO", c25.ARM_KO_ONLY, f"R{index}", value])
    for index, value in enumerate((950.0, 951.0, 952.0), start=1):
        arrays.append(
            ["PP_0812-15_KO with PP_0815", c25.ARM_KO_PLUS_CRISPRI, f"R{index}", value]
        )
    # The exact genotype the Results sentence prints a titer for, so the prose L4 runs
    # against a real record rather than being skipped on the fixture.
    for index, value in enumerate(KO_ARRAY_PROSE_TITERS, start=1):
        arrays.append(
            [KO_ARRAY_PROSE_LINE, c25.ARM_KO_PLUS_CRISPRI, f"R{index}", value]
        )

    offtarget = book.create_sheet(c25.SHEET_OFFTARGET_TITER)
    offtarget.append(["Sample", "Replicate", "titer"])
    # The reference arm is bit-identical to Figure 6a's, and the targeting arm shares
    # exactly its first value: both of the release's own internal duplications.
    offtarget_target = [target["PP_0815"][0], 960.0, 961.0]
    for index in range(3):
        offtarget.append(
            [
                c25.OFFTARGET_REFERENCE_SAMPLE,
                f"R{index + 1}",
                non_target["PP_0815"][index],
            ]
        )
        offtarget.append(
            [c25.OFFTARGET_TARGET_SAMPLE, f"R{index + 1}", offtarget_target[index]]
        )
        for sample_index, sample in enumerate(OFFTARGET_SAMPLES):
            offtarget.append(
                [sample, f"R{index + 1}", 970.0 + sample_index * 10 + index]
            )

    titer_panel = book.create_sheet(c25.SHEET_OVEREXPRESSION_TITER)
    titer_panel.append(["Strain", "Replicate", "Inducer concentration", "Isoprenol"])
    levels = (c25.OVEREXPRESSION_UNINDUCED_LEVEL, *c25.OVEREXPRESSION_INDUCED_LEVELS)
    for label_index, label in enumerate(c25.OVEREXPRESSION_SHEET_LABELS.values()):
        for level_index, level in enumerate(levels):
            for replicate in (1, 2, 3):
                titer_panel.append(
                    [
                        label,
                        f"R{replicate}",
                        level,
                        1000.0 + label_index * 100 + level_index * 10 + replicate,
                    ]
                )
        # The sheet releases the control as two uninduced blocks under one name.
        for replicate in (1, 2, 3):
            titer_panel.append(
                [
                    c25.OVEREXPRESSION_CONTROL_STRAIN,
                    f"R{replicate}",
                    c25.OVEREXPRESSION_UNINDUCED_LEVEL,
                    1200.0 + label_index * 10 + replicate,
                ]
            )

    proteome_panel = book.create_sheet(c25.SHEET_OVEREXPRESSION_PROTEOME)
    proteome_panel.append(
        [
            "Protein.Group",
            "Protein.Names",
            "Protein",
            "Protein.Description",
            "Sample",
            "Strain",
            "Inducer concentration",
            "Replicate",
            "Top_3pep_counts_mean",
            "%_of protein_abundance_Top3-method",
            "log10_%_abundance",
        ]
    )
    operons = {
        "pSTABL1": ("Phnw", "Phnx"),
        "pSTABL2": ("Pp_2791", "Pp_2792", "Pp_2793", "Pp_2794"),
    }
    for label, keys in operons.items():
        samples = [
            (
                f"{label}_Condition_{index + 1}",
                level,
                c25.OVEREXPRESSION_SHEET_LABELS[label],
            )
            for index, level in enumerate(reversed(c25.OVEREXPRESSION_INDUCED_LEVELS))
        ]
        samples.append(
            (
                f"{label}_Condition_{len(c25.OVEREXPRESSION_INDUCED_LEVELS) + 1}",
                c25.OVEREXPRESSION_UNINDUCED_LEVEL,
                c25.OVEREXPRESSION_SHEET_LABELS[label],
            )
        )
        samples.append(
            (
                f"{label}_Control",
                c25.OVEREXPRESSION_UNINDUCED_LEVEL,
                c25.OVEREXPRESSION_CONTROL_STRAIN,
            )
        )
        for sample_index, (sample, level, strain) in enumerate(samples):
            for key_index, key in enumerate(keys):
                for replicate in (1, 2, 3):
                    proteome_panel.append(
                        [
                            f"Q{key}",
                            f"Q{key}_PSEPK",
                            key,
                            OVEREXPRESSION_KEY_DESCRIPTIONS.get(
                                key, f"synthetic {key}"
                            ),
                            sample,
                            strain,
                            level,
                            f"R{replicate}",
                            2000.0 + sample_index * 100 + key_index * 10 + replicate,
                            1e-05,
                            -5,
                        ]
                    )


def _write_targets(path: Path, means: dict[str, float]) -> None:
    """A Supplementary Data 1 workbook: two preamble rows, then the header."""
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append(["Supplementary Table 1: List of gene targets from this study"])
    sheet.append([None])
    sheet.append(
        [
            "Locus number",
            "Protein name",
            "Source (Flux-RETAP or Heuristic) 1",
            "RbTn-Seq Data?",
            "Mean isoprenol titer (mg/L)",
            "dCas9/control",
            "POI/control",
            "Passed DBTL0 filter?",
            "Used after DBTL2/3?",
        ]
    )
    for name, mean in sorted(means.items()):
        sheet.append(
            [
                name,
                f"synthetic {name}",
                "FR",
                "N",
                round(mean, 2),
                0.2,
                0.3,
                "True",
                "False",
            ]
        )
    book.save(path)


def _sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- #
# The deposited Dryad campaign proteome, in miniature.
#
# Seven accessions, one per branch of the UniProt crosswalk: four reach a locus by both
# the GOA route and the panel sheet's accession -> symbol route and agree, one reaches a
# DIFFERENT locus on each route, one names two loci, and one reaches none. The matrix
# carries the same cultures as the synthetic ``Figure 4b`` bar three, so the titer join
# has a missing set to name, and every row's present cells sum to exactly 100.
# --------------------------------------------------------------------------- #
#: ``accession -> locus``, agreeing on both routes. The accession spelling is the one
#: the synthetic Source Data proteome sheet files that locus' key under.
CAMPAIGN_AGREEING: dict[str, str] = {
    "QPP_0368": "PP_0368",
    "QPP_0378": "PP_0378",
    "QPP_0528": "PP_0528",
    "QPP_0812": "PP_0812",
}
#: The one accession the two routes send to different loci, as the release's two do.
CAMPAIGN_DISAGREEING = "QPP_0815"
CAMPAIGN_DISAGREEING_GOA = "PP_0813"
CAMPAIGN_DISAGREEING_SHEET = "PP_0815"
#: The accession the GOA file gives two locus tags, and the one it gives none.
CAMPAIGN_MULTI_LOCUS = "QMULTI"
CAMPAIGN_MULTI_LOCI: tuple[str, str] = ("PP_0977", "PP_1593")
CAMPAIGN_UNMAPPED = "QNONE"
CAMPAIGN_ACCESSIONS: tuple[str, ...] = (
    *CAMPAIGN_AGREEING,
    CAMPAIGN_DISAGREEING,
    CAMPAIGN_MULTI_LOCUS,
    CAMPAIGN_UNMAPPED,
)
#: Accessions that reach exactly one locus: the four agreeing plus the disagreeing one.
CAMPAIGN_RESOLVED_ACCESSIONS = len(CAMPAIGN_AGREEING) + 1
#: Raw per-row weights, before the row is normalized to 100.
CAMPAIGN_WEIGHTS: dict[str, float] = {
    "QPP_0368": 30.0,
    "QPP_0378": 20.0,
    "QPP_0528": 10.0,
    "QPP_0812": 15.0,
    CAMPAIGN_DISAGREEING: 10.0,
    CAMPAIGN_MULTI_LOCUS: 5.0,
    CAMPAIGN_UNMAPPED: 10.0,
}
#: The accession blank in every culture of one strain-cycle, which is what makes that
#: record's key set a strict SUBSET of its cycle control's.
CAMPAIGN_BLANKED = "QPP_0528"
CAMPAIGN_BLANKED_STRAIN: tuple[str, int] = ("PP_0378", 0)
#: The accession whose cell is a released 0 in the matrix's first culture.
CAMPAIGN_ZEROED = "QPP_0812"
#: Cultures the synthetic Source Data has and the matrix does not: R4-R6 of the one
#: six-replicate construct, so the strain-cycle survives on its first three.
CAMPAIGN_MISSING_REPLICATES: tuple[int, ...] = (4, 5, 6)
#: Strain-cycles the synthetic matrix groups into: the five single-guide DBTL0
#: constructs, the six-replicate one, the filler one and the eight combinations.
SYNTHETIC_CAMPAIGN_RECORDS = (
    len(SINGLE_GUIDE_TARGETS)
    + 2
    + sum(len(group) for group in COMBINATION_CONSTRUCTS.values())
)
#: The cycle whose ``Line`` cell carries the release's unexplained ``PRT1093_`` prefix.
CAMPAIGN_PREFIXED_CYCLE = 6
CAMPAIGN_LINE_PREFIX = "PRT1093_"
CAMPAIGN_README = (
    "# Synthetic Dryad README\n\nLine: (str) The line name with the replicate ID "
    "removed\n"
)


def _campaign_cultures() -> list[tuple[str, int, int, float]]:
    """``(construct, cycle, replicate, titer)`` of every culture the matrix carries."""
    out: list[tuple[str, int, int, float]] = []
    for line, cycle, _is_control, titer, _passed in _titer_rows():
        match = c25.REPLICATE_RE.match(line)
        assert match is not None
        construct = match.group("base")
        replicate = int(match.group("replicate"))
        if (
            construct == SIX_REPLICATE_CONSTRUCT
            and replicate in CAMPAIGN_MISSING_REPLICATES
        ):
            continue
        out.append((construct, cycle, replicate, titer))
    return out


def _campaign_row_cells(index: int, construct: str, cycle: int) -> dict[str, float]:
    """One culture's present cells, normalized so the row sums to exactly 100."""
    weights = {a: w + index * 0.01 for a, w in CAMPAIGN_WEIGHTS.items()}
    if (construct, cycle) == CAMPAIGN_BLANKED_STRAIN:
        del weights[CAMPAIGN_BLANKED]
    if index == 0:
        weights[CAMPAIGN_ZEROED] = 0.0
    total = sum(weights.values())
    return {a: 100.0 * w / total for a, w in weights.items()}


def _write_campaign_matrix(path: Path) -> None:
    """The deposited Top3 matrix in the released column order."""
    rows: list[dict[str, Any]] = []
    for index, (construct, cycle, replicate, titer) in enumerate(_campaign_cultures()):
        cells = _campaign_row_cells(index, construct, cycle)
        line_cell = construct
        if cycle == CAMPAIGN_PREFIXED_CYCLE:
            line_cell = f"{CAMPAIGN_LINE_PREFIX}{construct}"
        row: dict[str, Any] = {
            "DBTL_Cycle": cycle,
            "Line_name": f"{construct}-R{replicate}",
            "Line": line_cell,
            "Replicate": replicate,
            "Isoprenol_titer": titer,
            "Isoprenol_titer_units": c25.DRYAD_TITER_UNIT,
        }
        for accession in CAMPAIGN_ACCESSIONS:
            row[accession] = cells.get(accession, "")
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def _write_campaign_metadata(path: Path) -> None:
    """The deposited per-culture metadata CSV, BOM and all."""
    rows: list[dict[str, Any]] = []
    for construct, cycle, replicate, _titer in _campaign_cultures():
        line_cell = construct
        if cycle == CAMPAIGN_PREFIXED_CYCLE:
            line_cell = f"{CAMPAIGN_LINE_PREFIX}{construct}"
        is_control = construct.startswith(c25.KO_ARRAY_CONTROL_LINE)
        rows.append(
            {
                "DBTL_Cycle": cycle,
                "Line_name": f"{construct}-R{replicate}",
                "Line": line_cell,
                "Genes_targeted_for_CRISPRi": "" if is_control else line_cell,
                **c25.CAMPAIGN_ENVIRONMENT_COLUMNS,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def _write_dryad_deposit(root: Path) -> dict[str, str]:
    """Write the four deposited Dryad files; return ``relpath -> sha256``."""
    directory = root / c25.DRYAD_DIR_REL
    directory.mkdir(parents=True, exist_ok=True)
    matrix = directory / c25.DRYAD_TOP3_FILENAME
    metadata = directory / c25.DRYAD_METADATA_FILENAME
    readme = directory / c25.DRYAD_README_FILENAME
    _write_campaign_matrix(matrix)
    _write_campaign_metadata(metadata)
    readme.write_text(CAMPAIGN_README)
    archive = directory / c25.DRYAD_ZIP_FILENAME
    with zipfile.ZipFile(archive, "w") as handle:
        for member in (matrix, metadata, readme):
            handle.write(member, arcname=member.name)
    return {
        c25.DRYAD_TOP3_REL: _sha256_bytes(matrix),
        c25.DRYAD_METADATA_REL: _sha256_bytes(metadata),
        c25.DRYAD_README_REL: _sha256_bytes(readme),
        c25.DRYAD_ZIP_REL: _sha256_bytes(archive),
    }


def _write_registry_deposit(root: Path) -> str:
    """Write a miniature of the deposited pIY989 map; return its sha256.

    A GenBank carrying the two identical linker-1 copies with their real flanks, which
    is the structure the repair acts on, at miniature coordinates. The released
    coordinates and the derivation of the repaired vector are asserted against the REAL
    deposit under ``-m data``, because they are facts about those bytes.
    """
    directory = root / c25.REGISTRY_DIR_REL
    directory.mkdir(parents=True, exist_ok=True)
    unit = (
        c25.DCAS9_VECTOR_LINKER_SUFFIX
        + c25.DCAS9_VECTOR_L1_SEQUENCE
        + c25.DCAS9_VECTOR_LINKER_PREFIX
    )
    sequence = ("AAAA" + unit) * 2 + "TTTT"
    lines = [
        f"LOCUS       {c25.REGISTRY_PIY989_PART_ID[:10]}"
        f"             {len(sequence)} bp    DNA     circular",
        f"ACCESSION   {c25.REGISTRY_PIY989_FILENAME}",
        "FEATURES             Location/Qualifiers",
        f"     source          1..{len(sequence)}",
        "                     /label=recombinant plasmid",
        "ORIGIN",
    ]
    for offset in range(0, len(sequence), 60):
        chunk = sequence[offset : offset + 60].lower()
        groups = " ".join(chunk[i : i + 10] for i in range(0, len(chunk), 10))
        lines.append(f"{offset + 1:>9} {groups}")
    lines.append("//")
    path = directory / c25.REGISTRY_PIY989_FILENAME
    path.write_text("\n".join(lines) + "\n")
    (directory / "DEPOSIT.md").write_text("# synthetic deposit record\n")
    return _sha256_bytes(path)


def _write_code_release(mirror_root: Path, source_data: Path) -> dict[str, str]:
    """Write a miniature of the authors' code release into ``mirror_root``.

    The four Figure S12 tables are CSV exports of the synthetic workbook's own two
    overexpression sheets, split the way the release splits them (one file per label,
    the Control rows shared between them), so
    :func:`assert_overexpression_unit_source` has a real export to compare the sheets
    against. The notebook carries the unit line in as many code cells as the real one.
    The four per-replicate proteome tables are placeholders: no loader reads them, and
    the deposit only records their bytes.
    """
    code_dir = mirror_root / c25.CODE_DIR_REL
    code_dir.mkdir(parents=True, exist_ok=True)
    book = openpyxl.load_workbook(source_data, read_only=True, data_only=True)
    try:
        labels = list(c25.OVEREXPRESSION_SHEET_LABELS)
        for sheet, tables, column in (
            (c25.SHEET_OVEREXPRESSION_TITER, c25.CODE_PSTABL_TITER, "Strain"),
            (c25.SHEET_OVEREXPRESSION_PROTEOME, c25.CODE_PSTABL_PROTEOME, "Sample"),
        ):
            rows = list(book[sheet].iter_rows(values_only=True))
            header = list(rows[0])
            index = header.index(column)
            split: dict[str, list[list[Any]]] = {label: [] for label in labels}
            controls = 0
            for row in rows[1:]:
                cell = str(row[index])
                owner = next((label for label in labels if label in cell), None)
                if owner is None:
                    # A Control row: the release puts half in each label's file.
                    owner = labels[controls // 3 % len(labels)]
                    controls += 1
                split[owner].append(list(row))
            for label, body in split.items():
                path = code_dir / osp.basename(c25.CODE_RELEASE_FILES[tables[label]][0])
                with open(path, "w", newline="", encoding="utf-8") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(header)
                    writer.writerows(body)
    finally:
        book.close()
    notebook = {
        "cells": [
            {
                "cell_type": "code",
                "source": [
                    'filename = "pSTABL1_GCFID.csv"\n',
                    f"{c25._Q_CODE_INDUCER_UM}\n",
                ],
            }
            for _ in range(c25.CODE_INDUCER_UM_CELLS)
        ],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (
        code_dir / osp.basename(c25.CODE_RELEASE_FILES[c25.CODE_FIG_S12_NB][0])
    ).write_text(json.dumps(notebook), encoding="utf-8")
    for path_in_repo in (
        *c25.CODE_DBTL_PROTEOME.values(),
        *c25.CODE_FIG6_PROTEOME.values(),
    ):
        relpath = c25.CODE_RELEASE_FILES[path_in_repo][0]
        (code_dir / osp.basename(relpath)).write_text(
            f"Protein.Group,Sample,Replicate\nQ00000,{osp.basename(relpath)},R1\n",
            encoding="utf-8",
        )
    return {
        relpath: _sha256_bytes(code_dir / osp.basename(relpath))
        for relpath, _, _ in c25.CODE_RELEASE_FILES.values()
    }


#: Which module constant pins which deposited Dryad file.
_DRYAD_PIN_OF_REL: dict[str, str] = {
    c25.DRYAD_TOP3_REL: "DRYAD_TOP3_SHA256",
    c25.DRYAD_METADATA_REL: "DRYAD_METADATA_SHA256",
    c25.DRYAD_README_REL: "DRYAD_README_SHA256",
    c25.DRYAD_ZIP_REL: "DRYAD_ZIP_SHA256",
}


def _synthetic_crosswalk() -> UniProtLocusCrosswalk:
    """What a GOA proteome file would say about :data:`CAMPAIGN_ACCESSIONS`."""
    return UniProtLocusCrosswalk(
        assembly_set=c25.KT2440_ASSEMBLY_SET,
        member="synthetic.goa",
        sha256="f" * 64,
        rows=len(CAMPAIGN_ACCESSIONS),
        single={**CAMPAIGN_AGREEING, CAMPAIGN_DISAGREEING: CAMPAIGN_DISAGREEING_GOA},
        multi={CAMPAIGN_MULTI_LOCUS: CAMPAIGN_MULTI_LOCI},
    )


@pytest.fixture
def synthetic_mirror(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A raw mirror under ``tmp_path`` built by the module's own deposit function.

    The two workbooks are written here, their real digests are monkeypatched over the
    module's pins, and `deposit_raw_mirror` writes the mirror and its manifest. That
    exercises the deposit, the manifest round trip and both loaders' `download`
    without a network call or a read of the real ``$DATA_ROOT``.
    """
    staging = tmp_path / "staging"
    staging.mkdir()
    source_data = staging / c25.SOURCE_DATA_FILENAME
    targets = staging / c25.TARGETS_FILENAME
    plasmids = staging / c25.PLASMIDS_FILENAME
    arrays = staging / c25.ARRAYS_FILENAME
    _write_source_data(source_data)
    _write_targets(targets, _target_means(_titer_rows()))
    _write_plasmid_workbook(plasmids, _SYNTHETIC_PLASMIDS)
    _write_array_workbook(arrays, _synthetic_mirror_arrays())
    monkeypatch.setattr(c25, "SOURCE_DATA_SHA256", _sha256_bytes(source_data))
    monkeypatch.setattr(c25, "TARGETS_SHA256", _sha256_bytes(targets))
    monkeypatch.setattr(c25, "PLASMIDS_SHA256", _sha256_bytes(plasmids))
    monkeypatch.setattr(c25, "ARRAYS_SHA256", _sha256_bytes(arrays))
    # The miniature array table holds two arrays per cycle, not the released 60.
    monkeypatch.setattr(c25, "EXPECTED_ARRAYS_PER_CYCLE", SYNTHETIC_ARRAYS_PER_CYCLE)
    monkeypatch.setattr(
        c25, "EXPECTED_BUILT_ARRAYS", SYNTHETIC_ARRAYS_PER_CYCLE * len(c25.ARRAY_CYCLES)
    )
    # The two counts the module pins to the REAL workbook. The fixture is a miniature
    # of the released shape, not of its size, so the pins are re-pointed at what it
    # holds; the released numbers are asserted by the dev-tree build and its report.
    monkeypatch.setattr(c25, "OFFTARGET_CANDIDATE_TARGETS", OFFTARGET_DISTINCT_TARGETS)
    monkeypatch.setattr(
        c25, "EXPECTED_PANEL_TITER_RECORDS", SYNTHETIC_PANEL_TITER_RECORDS
    )
    # The culture, strain-cycle and six-culture counts the module pins to the REAL
    # workbook (#776: one record per released culture). The miniature holds one
    # six-culture strain-cycle and triplicates for the rest.
    synthetic_groups = _synthetic_titer_groups()
    monkeypatch.setattr(
        c25, "EXPECTED_CRISPRI_TITER_RECORDS", sum(synthetic_groups.values())
    )
    monkeypatch.setattr(c25, "EXPECTED_CRISPRI_STRAIN_CYCLES", len(synthetic_groups))
    monkeypatch.setattr(
        c25,
        "EXPECTED_SIX_REPLICATE_STRAIN_CYCLES",
        sum(1 for n in synthetic_groups.values() if n == 6),
    )
    monkeypatch.setattr(
        c25, "EXPECTED_FOLD_CHANGE_RECORDS_FIG5B", len(FOLD_CHANGE_CONTRASTS)
    )
    monkeypatch.setattr(
        c25, "EXPECTED_FOLD_CHANGE_RECORDS", SYNTHETIC_FOLD_CHANGE_RECORDS
    )
    monkeypatch.setattr(c25, "KO_FOLD_CHANGE_UNSOURCED_REASONS", FOLD_CHANGE_UNSOURCED)
    # The miniature carries four fold-change keys, one of which no layer resolves, so
    # its resolved fraction is 0.75 where the released sheets' is 0.9866. The released
    # threshold is asserted by the dev-tree build and its report, not here.
    monkeypatch.setattr(
        c25.ProteomeFoldChangeCarruthers2025Dataset,
        "MIN_RESOLVED_FRACTION",
        (len(FOLD_CHANGE_KEYS) - 1) / len(FOLD_CHANGE_KEYS),
    )
    data_root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    # The Dryad campaign proteome is a MANUAL deposit, so the fixture puts its four
    # files in place exactly as the owner's browser download does and re-points the
    # module's pins at them; `deposit_raw_mirror` then verifies and describes them.
    for relpath, digest in _write_dryad_deposit(data_root / c25.RAW_DIR_REL).items():
        monkeypatch.setattr(c25, _DRYAD_PIN_OF_REL[relpath], digest)
    # The pre-repair vector's map is a manual deposit for a different reason: the JBEI
    # registry answers an anonymous client with 403 on every sequence route.
    monkeypatch.setattr(
        c25,
        "REGISTRY_PIY989_SHA256",
        _write_registry_deposit(data_root / c25.RAW_DIR_REL),
    )
    # The code release is FETCHED (a public repository at a pinned commit), so the
    # fixture writes a miniature of it in place and re-points every pin at those bytes:
    # the deposit then describes them without a clone, exactly as it does for Dryad.
    digests = _write_code_release(data_root / c25.RAW_DIR_REL, source_data)
    monkeypatch.setattr(
        c25,
        "CODE_RELEASE_FILES",
        {
            path_in_repo: (relpath, role, digests[relpath])
            for path_in_repo, (relpath, role, _) in c25.CODE_RELEASE_FILES.items()
        },
    )
    monkeypatch.setattr(
        c25,
        "UNIT_SOURCE_PINS",
        tuple(
            (relpath, name, digests[relpath])
            for relpath, name, _ in c25.UNIT_SOURCE_PINS
        ),
    )
    root = c25.deposit_raw_mirror(
        source_data_path=source_data,
        targets_path=targets,
        plasmids_path=plasmids,
        arrays_path=arrays,
        data_root=str(data_root),
    )
    assert root == c25.raw_mirror_dir(str(data_root))
    return data_root


# --- the deposit itself ---------------------------------------------------- #
def test_the_deposit_writes_both_files_and_a_manifest_that_pins_them(
    synthetic_mirror: Path,
) -> None:
    """Four scripted `pmc_cloud` records, the four manual Dryad ones, the vector map,
    then the code release's nine.
    """
    manifest = c25.load_manifest(str(synthetic_mirror))
    assert manifest.citation_key == c25.CITATION_KEY
    assert manifest.doi == c25.DOI
    assert manifest.title == c25.TITLE
    assert [record.path for record in manifest.files] == [
        c25.SOURCE_DATA_REL,
        c25.TARGETS_REL,
        c25.PLASMIDS_REL,
        c25.ARRAYS_REL,
        c25.DRYAD_ZIP_REL,
        c25.DRYAD_TOP3_REL,
        c25.DRYAD_METADATA_REL,
        c25.DRYAD_README_REL,
        c25.REGISTRY_PIY989_REL,
        *(relpath for relpath, _, _ in c25.CODE_RELEASE_FILES.values()),
    ]
    for record in manifest.files[:4]:
        assert record.role == ROLE_SI_DATA
        assert record.retrieval is not None
        assert record.retrieval.method is RetrievalMethod.pmc_cloud
        assert record.retrieval.retriever == (
            "torchcell.literature.retrieve.pmc_cloud_object"
        )
        assert record.retrieval.params["key"].startswith("PMC12748988.1/")
        assert record.retrieval.sha256 == record.sha256
    assert c25.manifest_sha256(manifest, c25.SOURCE_DATA_REL) == c25.SOURCE_DATA_SHA256
    assert len(manifest.si_data_sources) == 14
    assert manifest.provenance_complete is True


def test_the_four_dryad_files_are_manual_browser_records_carrying_the_recipe(
    synthetic_mirror: Path,
) -> None:
    """Each manual deposit records the recipe, the depositor and its own digest.

    The zip is the bytes that ARRIVED and is recorded as raw data beside the three
    members a loader reads, so a rebuild re-runs one recipe and verifies four digests.
    """
    manifest = c25.load_manifest(str(synthetic_mirror))
    dryad = {record.path: record for record in manifest.files[4:8]}
    assert set(dryad) == {
        c25.DRYAD_ZIP_REL,
        c25.DRYAD_TOP3_REL,
        c25.DRYAD_METADATA_REL,
        c25.DRYAD_README_REL,
    }
    assert dryad[c25.DRYAD_README_REL].role == ROLE_SI_DATA
    assert {dryad[rel].role for rel in (c25.DRYAD_ZIP_REL, c25.DRYAD_TOP3_REL)} == {
        ROLE_RAW_DATA
    }
    for relpath, record in dryad.items():
        assert record.source == f"https://doi.org/{c25.DRYAD_DOI}"
        assert record.retrieval is not None
        assert record.retrieval.method is RetrievalMethod.manual_browser
        assert record.retrieval.retriever == "manual"
        assert record.retrieval.retrieved_at == c25.DRYAD_RETRIEVED_AT
        assert record.retrieval.sha256 == record.sha256
        params = record.retrieval.params
        assert params["retrieval_command"] == c25.DRYAD_MANUAL_RECIPE
        assert params["retrieved_by"] == c25.DRYAD_RETRIEVED_BY
        assert params["deposit_record"] == f"{c25.DRYAD_DIR_REL}/DEPOSIT.md"
        assert params["checksums"] == f"{c25.DRYAD_DIR_REL}/SHA256SUMS.txt"
        assert c25.manifest_sha256(manifest, relpath) == record.sha256


def test_the_registry_map_is_a_manual_browser_record_carrying_its_clearance(
    synthetic_mirror: Path,
) -> None:
    """The vector map records the recipe, the depositor and the licensing clearance.

    Its own method is ``manual_browser`` like Dryad's but for an unrelated reason, so it
    carries its own recipe rather than sharing Dryad's.
    """
    manifest = c25.load_manifest(str(synthetic_mirror))
    record = next(r for r in manifest.files if r.path == c25.REGISTRY_PIY989_REL)
    assert record.role == ROLE_RAW_DATA
    assert record.source == c25.REGISTRY_PIY989_URL
    assert record.retrieval is not None
    assert record.retrieval.method is RetrievalMethod.manual_browser
    assert record.retrieval.retriever == "manual"
    assert record.retrieval.retrieved_at == c25.REGISTRY_RETRIEVED_AT
    assert record.retrieval.sha256 == record.sha256
    params = record.retrieval.params
    assert params["retrieval_command"] == c25.REGISTRY_MANUAL_RECIPE
    assert params["retrieved_by"] == c25.REGISTRY_RETRIEVED_BY
    assert params["licensing"] == c25.REGISTRY_LICENSE_SIGNOFF
    assert params["deposit_record"] == f"{c25.REGISTRY_DIR_REL}/DEPOSIT.md"
    assert "JPUB_024315 carries NO sequence" in params["dataset"]


def test_the_registry_record_refuses_an_absent_deposit_and_names_the_recipe(
    tmp_path: Path,
) -> None:
    """An absent map raises WITH the only instructions that reproduce it."""
    with pytest.raises(RuntimeError, match="public-registry.jbei.org"):
        c25.registry_artifact_records(tmp_path)


def test_the_linker_sequences_reconstruct_from_the_yunus_oligo_pairs() -> None:
    """L1 and L7 are built the same way from the released oligo table.

    Yunus' Supplementary Note 2 gives each linker as a pair: an ``_L`` oligo carrying a
    4 nt ``CTCG`` overhang plus a 33 nt core, and an ``_A`` adapter of 12 nt. Dropping
    the overhang and appending the partner's adapter gives the 45-mer that sits in the
    plasmid, and the reverse complement of the prefix oligo must end with that adapter
    followed by ``GTCC``. Both linkers satisfy it, which is what makes the L7
    reconstruction a measurement rather than an analogy.
    """
    s1_l, p1_a = "CTCGTTACTTACGACACTCCGAGACAGTCAGAGGGTA", "TTTATTGAACTA"
    s7_l, p7_a = "CTCGAACTTTTACGGGTGCCGACTCACTATTACAGAC", "TTACTACAATCT"
    p1_l = "GGACTAGTTCAATAAATACCCTCTGACTGTCTCGGAG"
    p7_l = "GGACAGATTGTAGTAAGTCTGTAATAGTGAGTCGGCA"
    rc = lambda s: s[::-1].translate(str.maketrans("ACGT", "TGCA"))  # noqa: E731
    assert s1_l[4:] + p1_a == c25.DCAS9_VECTOR_L1_SEQUENCE
    assert s7_l[4:] + p7_a == c25.DCAS9_VECTOR_L7_SEQUENCE
    assert len(c25.DCAS9_VECTOR_L1_SEQUENCE) == 45
    assert len(c25.DCAS9_VECTOR_L7_SEQUENCE) == 45
    assert rc(p1_l).endswith(p1_a + c25.DCAS9_VECTOR_LINKER_PREFIX)
    assert rc(p7_l).endswith(p7_a + c25.DCAS9_VECTOR_LINKER_PREFIX)
    assert c25.DCAS9_VECTOR_L1_SEQUENCE != c25.DCAS9_VECTOR_L7_SEQUENCE


@pytest.mark.data
@requires_mirror
def test_the_deposited_map_carries_linker_1_twice_as_one_direct_repeat() -> None:
    """pIY989's own bytes, 11,329 bp, with the repeat the repair removed.

    Measured on sha256 ``835a5e28...``: the 55 bp unit suffix + L1 + prefix occurs
    exactly twice and nowhere else, at the two sites the GenBank labels
    ``Neutral Linker 1``. L7 is absent, as a replacement part must be.
    """
    sequence = c25.read_piy989_sequence()
    assert len(sequence) == 11329
    assert sequence.count(c25.DCAS9_VECTOR_L1_SEQUENCE) == 2
    assert sequence.count(c25.DCAS9_VECTOR_L7_SEQUENCE) == 0
    for start, end in c25.DCAS9_VECTOR_L1_SITES:
        assert sequence[start - 1 : end] == c25.DCAS9_VECTOR_L1_SEQUENCE
    starts = c25.dcas9_vector_repeat_sites()
    assert starts == tuple(
        start - len(c25.DCAS9_VECTOR_LINKER_SUFFIX)
        for start, _end in c25.DCAS9_VECTOR_L1_SITES
    )


@pytest.mark.data
@requires_mirror
def test_the_repair_derives_as_one_linker_substitution_and_destroys_the_repeat() -> (
    None
):
    """The repaired vector is DERIVED, 45 bases for 45, and is never released bytes.

    pDBTL3-6_Vector was never publicly deposited, so this reconstruction is all we can
    have. It must change nothing but the one site: same length, one L1 copy left, one
    L7 gained, and every base outside the edit identical.
    """
    before = c25.read_piy989_sequence()
    after = c25.derived_dbtl3_6_vector_sequence()
    start, end = c25.DCAS9_VECTOR_REPAIRED_SITE
    assert len(after) == len(before) == 11329
    assert after.count(c25.DCAS9_VECTOR_L1_SEQUENCE) == 1
    assert after.count(c25.DCAS9_VECTOR_L7_SEQUENCE) == 1
    assert after[start - 1 : end] == c25.DCAS9_VECTOR_L7_SEQUENCE
    assert before[: start - 1] == after[: start - 1]
    assert before[end:] == after[end:]
    # The repeat the failure mode needs is gone.
    unit = (
        c25.DCAS9_VECTOR_LINKER_SUFFIX
        + c25.DCAS9_VECTOR_L1_SEQUENCE
        + c25.DCAS9_VECTOR_LINKER_PREFIX
    )
    assert after.count(unit) == 1


def test_the_dryad_records_refuse_an_absent_deposit_and_name_the_recipe(
    tmp_path: Path,
) -> None:
    """An absent manual file raises WITH the only instructions that reproduce it."""
    with pytest.raises(RuntimeError, match="MANUAL RECIPE") as excinfo:
        c25.dryad_artifact_records(tmp_path)
    assert c25.DRYAD_MANUAL_RECIPE in str(excinfo.value)
    assert c25.DRYAD_ZIP_FILENAME in str(excinfo.value)


def test_the_dryad_records_refuse_a_deposited_file_off_its_pin(
    synthetic_mirror: Path,
) -> None:
    """A deposited file whose bytes drifted is detected, not followed."""
    root = c25.raw_mirror_dir(str(synthetic_mirror))
    (root / c25.DRYAD_README_REL).write_text("not the deposited README")
    with pytest.raises(Exception, match="sha256"):
        c25.dryad_artifact_records(root)


def test_the_deposit_is_idempotent_by_sha256(
    synthetic_mirror: Path, tmp_path: Path
) -> None:
    """Re-depositing the same bytes leaves the mirror alone."""
    deposited = c25.raw_mirror_dir(str(synthetic_mirror)) / c25.SOURCE_DATA_REL
    before = deposited.stat().st_mtime_ns
    c25.deposit_raw_mirror(
        source_data_path=tmp_path / "staging" / c25.SOURCE_DATA_FILENAME,
        targets_path=tmp_path / "staging" / c25.TARGETS_FILENAME,
        plasmids_path=tmp_path / "staging" / c25.PLASMIDS_FILENAME,
        arrays_path=tmp_path / "staging" / c25.ARRAYS_FILENAME,
        data_root=str(synthetic_mirror),
    )
    assert deposited.stat().st_mtime_ns == before


def test_the_deposit_refuses_a_mirror_file_whose_bytes_differ(
    synthetic_mirror: Path, tmp_path: Path
) -> None:
    """A differing mirror file raises rather than being overwritten."""
    deposited = c25.raw_mirror_dir(str(synthetic_mirror)) / c25.SOURCE_DATA_REL
    deposited.write_bytes(b"not the workbook")
    with pytest.raises(RuntimeError, match="exists with a different sha256; refusing"):
        c25.deposit_raw_mirror(
            source_data_path=tmp_path / "staging" / c25.SOURCE_DATA_FILENAME,
            targets_path=tmp_path / "staging" / c25.TARGETS_FILENAME,
            plasmids_path=tmp_path / "staging" / c25.PLASMIDS_FILENAME,
            arrays_path=tmp_path / "staging" / c25.ARRAYS_FILENAME,
            data_root=str(synthetic_mirror),
        )


def test_the_deposit_refuses_a_source_file_off_its_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every file is verified BEFORE anything is written, so nothing is deposited."""
    staging = tmp_path / "staging"
    staging.mkdir()
    source_data = staging / c25.SOURCE_DATA_FILENAME
    targets = staging / c25.TARGETS_FILENAME
    plasmids = staging / c25.PLASMIDS_FILENAME
    arrays = staging / c25.ARRAYS_FILENAME
    _write_source_data(source_data)
    _write_targets(targets, _target_means(_titer_rows()))
    _write_plasmid_workbook(plasmids, _SYNTHETIC_PLASMIDS)
    _write_array_workbook(arrays, _synthetic_mirror_arrays())
    monkeypatch.setattr(c25, "SOURCE_DATA_SHA256", "0" * 64)
    monkeypatch.setattr(c25, "TARGETS_SHA256", _sha256_bytes(targets))
    monkeypatch.setattr(c25, "PLASMIDS_SHA256", _sha256_bytes(plasmids))
    monkeypatch.setattr(c25, "ARRAYS_SHA256", _sha256_bytes(arrays))
    data_root = tmp_path / "data_root"
    with pytest.raises(Exception, match="sha256"):
        c25.deposit_raw_mirror(
            source_data_path=source_data,
            targets_path=targets,
            plasmids_path=plasmids,
            arrays_path=arrays,
            data_root=str(data_root),
        )
    assert not (data_root / c25.RAW_DIR_REL / c25.SOURCE_DATA_REL).exists()


def test_raw_mirror_dir_reads_data_root_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The mirror path is derived, never configured per call."""
    monkeypatch.setenv("DATA_ROOT", "/from_env")
    assert c25.raw_mirror_dir() == Path("/from_env") / c25.RAW_DIR_REL


# --- the readers' refusals ------------------------------------------------- #
def test_each_oracle_reader_refuses_a_changed_header(tmp_path: Path) -> None:
    """A renamed column means the pinned workbook is not the one these readers read."""
    path = tmp_path / "source.xlsx"
    _write_source_data(path)
    book = openpyxl.load_workbook(path)
    book[c25.SHEET_TARGET_MEANS]["B1"] = "Gene"
    book[c25.SHEET_CONTROLS]["C1"] = "Isoprenol"
    book[c25.SHEET_PROTEOME]["G1"] = "Signal"
    book.save(path)
    with pytest.raises(RuntimeError, match=f"{c25.SHEET_TARGET_MEANS} header changed"):
        c25.read_target_means(str(path))
    with pytest.raises(RuntimeError, match=f"{c25.SHEET_CONTROLS} header changed"):
        c25.read_control_titers(str(path))
    with pytest.raises(RuntimeError, match=f"{c25.SHEET_PROTEOME} header changed"):
        c25.read_proteome_rows(str(path))


def test_read_control_titers_refuses_a_cycle_label_that_is_not_dbtl(
    tmp_path: Path,
) -> None:
    """The cycle column is `DBTL-<n>`; anything else cannot be assigned to a cycle."""
    path = tmp_path / "source.xlsx"
    _write_source_data(path)
    book = openpyxl.load_workbook(path)
    book[c25.SHEET_CONTROLS]["B2"] = "round zero"
    book.save(path)
    with pytest.raises(RuntimeError, match="is not DBTL-<n>"):
        c25.read_control_titers(str(path))


def test_read_si_target_means_refuses_a_changed_header(tmp_path: Path) -> None:
    """Supplementary Data 1's two preamble rows and its header are both load bearing."""
    path = tmp_path / "targets.xlsx"
    _write_targets(path, {"PP_0815": 1.0})
    book = openpyxl.load_workbook(path)
    book.worksheets[0]["A3"] = "Gene"
    book.save(path)
    with pytest.raises(RuntimeError, match="Supplementary Data 1 header changed"):
        c25.read_si_target_means(str(path))


def test_read_proteome_rows_types_every_released_cell(tmp_path: Path) -> None:
    """Accession, entry name, symbol, description, sample, replicate and signal."""
    path = tmp_path / "source.xlsx"
    _write_source_data(path)
    rows = c25.read_proteome_rows(str(path))
    expected = (
        len(PROTEOME_SAMPLES)
        * 3
        * (len(PROTEOME_TAGS) + len(OVEREXPRESSION_KEYS) + 1 + 2)
    )
    assert len(rows) == expected
    first = rows[0]
    assert first.sample == c25.PROTEOME_REFERENCE_SAMPLE
    assert first.replicate == "R1"
    assert first.entry_name.endswith("_PSEPK")
    assert first.top3_signal == 0.0


def test_the_aggregation_refuses_a_protein_with_no_replicate_values() -> None:
    """An empty cell list has no mean, so it is refused rather than imputed."""
    with pytest.raises(RuntimeError, match="no replicate values"):
        c25.ProteomeCarruthers2025Dataset._aggregate({"PP_0001": []}, "sample")


# --- the chassis builder over the synthetic annotation --------------------- #
def test_the_chassis_background_resolves_every_symbol_it_types(
    synthetic_kt2440: Any,
) -> None:
    """Eight alleles, three carrying the stated span, all sourced."""
    background = c25.chassis_background(synthetic_kt2440)
    assert background.name == c25.CHASSIS_STRAIN
    assert background.parents == ["KT2440"]
    assert background.genotype_statement == c25._Q_SI_TABLE2
    assert len(background.provenance or []) == 4
    assert {a.gene_name: a.systematic_gene_name for a in background.alleles} == {
        "phaA": "PP_5003",
        "phaB": "PP_5004",
        "mvaB": "PP_3540",
        "hbdH": "PP_3073",
        "ldhA": "PP_1649",
        "zwfB": "PP_4042",
        "gntZ": "PP_4043",
        "liuC": "PP_4066",
    }
    spanned = {a.gene_name for a in background.alleles if a.deleted_span is not None}
    assert spanned == {"zwfB", "gntZ", "liuC"}
    for allele in background.alleles:
        assert allele.edit is AlleleEdit.full_deletion
        assert allele.functional is False
        assert allele.gene_namespace == "pputida_kt2440_locus_tag"
    assert background.functional_copies("PP_4042") == 0
    assert background.functional_copies("PP_0815") == 1


def test_the_chassis_builder_stops_when_a_symbol_it_types_stops_resolving(
    synthetic_kt2440: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A symbol the annotation drops cannot be given a locus, so the build stops."""
    monkeypatch.setattr(
        c25,
        "CHASSIS_ALLELES",
        (
            *c25.CHASSIS_ALLELES,
            {
                "symbol": "nope",
                "allele": "Δnope",
                "in_span": False,
                "both_sources": True,
            },
        ),
    )
    with pytest.raises(RuntimeError, match="'nope' does not resolve to a"):
        c25.chassis_background(synthetic_kt2440)


def test_the_chassis_builder_stops_when_a_documented_gap_starts_resolving(
    synthetic_kt2440: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If `phaC` ever gains a locus, the note's gap is wrong and the build says so."""
    monkeypatch.setattr(c25, "CHASSIS_UNMAPPED_SYMBOLS", ("hbdH",))
    with pytest.raises(RuntimeError, match="it is documented as carrying no locus"):
        c25.chassis_background(synthetic_kt2440)


def test_the_reference_is_built_from_the_served_assembly_report(
    synthetic_kt2440: Any,
) -> None:
    """Species, strain and the GenBank accession, read from the deposited report."""
    reference = c25.chassis_reference(synthetic_kt2440)
    assert reference.species == "Pseudomonas putida"
    assert reference.strain == c25.CHASSIS_STRAIN
    assert reference.assembly_set == c25.KT2440_ASSEMBLY_SET
    assert reference.assembly_accession == "GCA_000007565.2"
    assert isinstance(reference, StrainReferenceGenome)


def test_standard_names_prefers_the_annotations_symbol_and_falls_back_to_the_tag(
    synthetic_kt2440: Any,
) -> None:
    """One gene carries one spelling; a symbol-free locus keeps its tag."""
    names = c25._standard_names(synthetic_kt2440, ["PP_3073", "PP_0815"])
    assert names == {"PP_3073": "hbdH", "PP_0815": "PP_0815"}


# --- both loaders, built end to end under tmp_path ------------------------- #
@pytest.fixture
def campaign_patches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Re-point the campaign family's released-shape pins at the synthetic deposit.

    The crosswalk itself is replaced rather than read: the synthetic assembly fixture
    serves no GOA proteome file, and what that reader does with real GAF bytes is
    asserted in ``tests/torchcell/datasets/test_bacteria_common.py``. Everything below
    the crosswalk, including the resolution split and both drop rules, is the code the
    real store runs.
    """
    monkeypatch.setattr(
        c25, "uniprot_locus_crosswalk", lambda *a, **k: _synthetic_crosswalk()
    )
    monkeypatch.setattr(
        c25, "EXPECTED_CAMPAIGN_PROTEOME_RECORDS", _synthetic_campaign_cultures()
    )
    monkeypatch.setattr(
        c25, "EXPECTED_CAMPAIGN_STRAIN_CYCLES", SYNTHETIC_CAMPAIGN_RECORDS
    )
    monkeypatch.setattr(
        c25,
        "EXPECTED_CAMPAIGN_CONTROL_CULTURES",
        _synthetic_campaign_control_cultures(),
    )
    monkeypatch.setattr(c25, "CAMPAIGN_CROSSWALK_SHARED", CAMPAIGN_RESOLVED_ACCESSIONS)
    monkeypatch.setattr(
        c25,
        "CAMPAIGN_CROSSWALK_DISAGREEMENTS",
        {CAMPAIGN_DISAGREEING: (CAMPAIGN_DISAGREEING_GOA, CAMPAIGN_DISAGREEING_SHEET)},
    )
    monkeypatch.setattr(
        c25.CampaignProteomeCarruthers2025Dataset,
        "MIN_RESOLVED_FRACTION",
        CAMPAIGN_RESOLVED_ACCESSIONS / len(CAMPAIGN_ACCESSIONS),
    )


@pytest.fixture
def built_campaign(
    synthetic_mirror: Path,
    synthetic_kt2440: Any,
    campaign_patches: None,
    tmp_path: Path,
) -> Any:
    """The campaign-proteome loader built over the synthetic Dryad deposit."""
    return c25.CampaignProteomeCarruthers2025Dataset(
        root=str(tmp_path / "build" / "campaign"), pputida_genome=synthetic_kt2440
    )


@pytest.fixture
def built_titer(synthetic_mirror: Path, synthetic_kt2440: Any, tmp_path: Path) -> Any:
    """The titer loader built over the synthetic mirror and annotation."""
    return c25.IsoprenolTiterCarruthers2025Dataset(
        root=str(tmp_path / "build" / "titer"), pputida_genome=synthetic_kt2440
    )


@pytest.fixture
def built_proteome(
    synthetic_mirror: Path, synthetic_kt2440: Any, tmp_path: Path
) -> Any:
    """The proteome loader built over the synthetic mirror and annotation."""
    return c25.ProteomeCarruthers2025Dataset(
        root=str(tmp_path / "build" / "proteome"), pputida_genome=synthetic_kt2440
    )


def test_the_titer_loader_writes_one_record_per_released_culture(
    built_titer: Any,
) -> None:
    """Cultures, not strains (#776): the 1,525-shaped arithmetic on a small fixture."""
    expected = sum(_synthetic_titer_groups().values())
    assert len(built_titer) == expected + SYNTHETIC_PANEL_TITER_RECORDS
    assert built_titer.experiment_class is ProductTiterExperiment
    assert built_titer.reference_class is ProductTiterExperimentReference
    assert built_titer.raw_file_names == [
        c25.SOURCE_DATA_FILENAME,
        c25.TARGETS_FILENAME,
        c25.PLASMIDS_FILENAME,
        c25.ARRAYS_FILENAME,
        *c25.UNIT_SOURCE_FILENAMES,
    ]
    record = built_titer[0]
    experiment = record["experiment"]
    dumped = experiment if isinstance(experiment, dict) else experiment.model_dump()
    kinds = {pert["perturbation_type"] for pert in dumped["genotype"]["perturbations"]}
    assert kinds == {"heterologous_pathway", "crispr_interference"}
    assert dumped["phenotype"]["titer_unit"] == ConcentrationUnit.ug_per_ml.value
    assert dumped["phenotype"]["sample_unit"] == SampleUnit.biological_replicate.value
    assert dumped["phenotype"]["n_samples"] == 1
    assert dumped["phenotype"]["titer_uncertainty"] is None
    assert dumped["phenotype"]["titer_se"] is None
    assert c25.REPLICATE_RE.match(dumped["phenotype"]["replicate_id"]) is not None


def test_the_titer_loader_writes_its_accounting_the_controls_and_the_filter(
    built_titer: Any,
) -> None:
    """One reference per cycle, the panels' drops, and the two side tables."""
    accounting = c25.BuildAccounting.model_validate_json(
        Path(osp.join(built_titer.root, "preprocess/build_accounting.json")).read_text()
    )
    accounting.check()
    assert accounting.source_rows == len(_titer_rows())
    assert accounting.control_rows == 90
    # Nothing is dropped: the induced overexpression cultures carry their dose in the
    # unit the code release states for the released column.
    assert accounting.dropped_records == 0
    assert accounting.rules == []
    assert accounting.kept_records == len(built_titer)
    assert accounting.reconciliation is not None
    assert accounting.reconciliation.resolved_fraction == 1.0
    # 11 hand-written notes: the nine that predate the dCas9-vector work plus the two
    # the Yunus deferral adds (what L7 IS, and the one accession the sources disagree on).
    assert len(accounting.notes) == 11 + len(
        json.loads(
            Path(osp.join(built_titer.root, "preprocess/panel_proofs.json")).read_text()
        )
    )

    controls = pd.read_csv(osp.join(built_titer.root, "preprocess/cycle_controls.csv"))
    assert controls["cycle"].tolist() == list(range(7))
    assert controls["n_control_cultures"].tolist() == [18] + [12] * 6
    assert (controls["cv_percent"] > 0).all()

    passes = pd.read_csv(osp.join(built_titer.root, "preprocess/pass_filter.csv"))
    assert len(passes) == len(built_titer) - SYNTHETIC_PANEL_TITER_RECORDS
    panels = pd.read_csv(
        osp.join(built_titer.root, "preprocess/source_data_panels.csv")
    )
    assert len(panels) == SYNTHETIC_PANEL_TITER_GROUPS
    assert panels["n_cultures"].tolist() == [3] * SYNTHETIC_PANEL_TITER_GROUPS
    assert set(panels["sheet"]) == {
        c25.SHEET_KO_PANEL,
        c25.SHEET_KO_ARRAYS,
        c25.SHEET_OFFTARGET_TITER,
        c25.SHEET_OVEREXPRESSION_TITER,
    }
    assert passes["n_cultures_in_group"].max() == 6
    filler = passes.loc[passes["construct"] == FILLER_CONSTRUCT].iloc[0]
    assert filler["non_targeting_tokens"] == "NT1"
    assert filler["n_targets"] == 1
    assert filler["replicate_id"].startswith(f"{FILLER_CONSTRUCT}-R")


def test_the_titer_loader_keeps_a_six_replicate_strain_as_six_records(
    built_titer: Any,
) -> None:
    """A strain cultured six times is six records, each one culture (#776)."""
    records = [built_titer[i] for i in range(len(built_titer))]
    phenotypes = [
        (
            record["experiment"]
            if isinstance(record["experiment"], dict)
            else record["experiment"].model_dump()
        )["phenotype"]
        for record in records
    ]
    assert {phenotype["n_samples"] for phenotype in phenotypes} == {1}
    labels = sorted(
        phenotype["replicate_id"]
        for phenotype in phenotypes
        if phenotype["replicate_id"].startswith(f"{SIX_REPLICATE_CONSTRUCT}-R")
    )
    assert labels == [f"{SIX_REPLICATE_CONSTRUCT}-R{n}" for n in range(1, 7)]


def test_the_titer_loader_builds_one_reference_per_cycle(built_titer: Any) -> None:
    """Seven cycle controls plus the panels' own, each with its own replicate count.

    The panels add one reference per ``Figure 6a`` KO background and one for the
    overexpression RFP control, whose six uninduced cultures the sheet releases as two
    blocks under one name. ``Figure 6d`` adds none: its control rows are DBTL6 cultures
    already stored, so those records reuse the DBTL6 reference.
    """
    index = json.loads(
        Path(
            osp.join(built_titer.root, "preprocess/experiment_reference_index.json")
        ).read_text()
    )
    assert len(index) == 7 + len(KO_PANEL_BACKGROUNDS) + 1
    counts = sorted(
        entry["reference"]["phenotype_reference"]["n_samples"] for entry in index
    )
    assert counts == [3] * len(KO_PANEL_BACKGROUNDS) + [6] + [12] * 6 + [18]


def test_the_proteome_loader_writes_one_record_per_replicate_and_drops_two_keys(
    built_proteome: Any,
) -> None:
    """One record per released (sample, replicate), both panels (#776)."""
    replicates = int(c25.PROTEOME_N_REPLICATES.value)
    assert len(built_proteome) == (
        (len(PROTEOME_SAMPLES) - 1) * replicates
        + c25.EXPECTED_OVEREXPRESSION_PROTEOME_RECORDS
    )
    assert built_proteome.raw_file_names == [
        c25.SOURCE_DATA_FILENAME,
        *c25.UNIT_SOURCE_FILENAMES,
    ]
    record = built_proteome[0]
    experiment = record["experiment"]
    dumped = experiment if isinstance(experiment, dict) else experiment.model_dump()
    abundance = dumped["phenotype"]["protein_abundance"]
    assert set(abundance) == set(PROTEOME_TAGS) | set(
        c25.OVEREXPRESSION_OPERONS["pSTABL1"]
    ) | set(c25.OVEREXPRESSION_OPERONS["pSTABL2"])
    assert dumped["phenotype"]["measurement_type"] == c25.PROTEOME_MEASUREMENT_TYPE
    assert set(dumped["phenotype"]["n_replicates"].values()) == {1}
    assert dumped["phenotype"]["protein_abundance_se"] is None
    assert dumped["phenotype"]["replicate_id"].endswith("/R1")
    kinds = Counter(
        pert["perturbation_type"] for pert in dumped["genotype"]["perturbations"]
    )
    assert kinds["heterologous_pathway"] == 5
    assert kinds["deletion_strain"] == 1
    assert kinds["crispr_interference"] == 1

    dropped = pd.read_csv(
        osp.join(built_proteome.root, "preprocess/dropped_protein_keys.csv")
    )
    assert set(dropped["protein_key"]) == {PROTEOME_UNRESOLVED, PROTEOME_MERGED}
    merged = dropped.loc[dropped["protein_key"] == PROTEOME_MERGED].iloc[0]
    assert merged["reason"] == "merged_accessions"
    assert merged["accessions"] == "P0AE22;Q88C43"
    unresolved = dropped.loc[dropped["protein_key"] == PROTEOME_UNRESOLVED].iloc[0]
    assert unresolved["reason"] == "not_a_locus_of_the_pinned_assembly"


def test_the_proteome_loader_records_the_target_control_and_the_off_target_samples(
    built_proteome: Any,
) -> None:
    """The PP_0815 guide for the positive control, each sample's own tag otherwise."""
    targets: list[str] = []
    for index in range(len(built_proteome)):
        experiment = built_proteome[index]["experiment"]
        dumped = experiment if isinstance(experiment, dict) else experiment.model_dump()
        targets.extend(
            pert["systematic_gene_name"]
            for pert in dumped["genotype"]["perturbations"]
            if pert["perturbation_type"] == "crispr_interference"
        )
    replicates = int(c25.PROTEOME_N_REPLICATES.value)
    assert sorted(targets) == sorted(["PP_0378", "PP_0815", "PP_0977"] * replicates)
    samples = pd.read_csv(osp.join(built_proteome.root, "preprocess/samples.csv"))
    conditions = [
        f"{label}_Condition_{index + 1}"
        for label in c25.OVEREXPRESSION_SHEET_LABELS
        for index in range(len(c25.OVEREXPRESSION_LEVELS))
    ]
    assert sorted(samples["sample"]) == sorted(
        [*PROTEOME_SAMPLES[1:], *conditions] * replicates
    )
    assert sorted(samples["replicate_id"]) == sorted(
        f"{sample}/R{n}"
        for sample in [*PROTEOME_SAMPLES[1:], *conditions]
        for n in range(1, replicates + 1)
    )
    by_sheet = dict(zip(samples["sample"], samples["sheet"], strict=False))
    assert by_sheet["pSTABL1_Condition_7"] == c25.SHEET_OVEREXPRESSION_PROTEOME
    n_keys = len(PROTEOME_TAGS) + len(OVEREXPRESSION_KEYS)
    assert set(samples["n_proteins"]) == {n_keys, 2, 4}
    # The overexpression records carry only the operon their own strain adds, and the
    # extra native copies are typed as gene additions rather than pathway genes.
    additions: list[str] = []
    for index in range(len(built_proteome)):
        experiment = built_proteome[index]["experiment"]
        dumped = experiment if isinstance(experiment, dict) else experiment.model_dump()
        additions.extend(
            pert["systematic_gene_name"]
            for pert in dumped["genotype"]["perturbations"]
            if pert["perturbation_type"] == "gene_addition"
        )
    assert sorted(additions) == sorted(
        [*c25.OVEREXPRESSION_OPERONS["pSTABL1"], *c25.OVEREXPRESSION_OPERONS["pSTABL2"]]
        * replicates
        * len(c25.OVEREXPRESSION_LEVELS)
    )


def test_the_proteome_loaders_accounting_names_both_drop_rules(
    built_proteome: Any,
) -> None:
    """No sample is dropped, and each key rule lists the keys it removed."""
    accounting = c25.BuildAccounting.model_validate_json(
        Path(
            osp.join(built_proteome.root, "preprocess/build_accounting.json")
        ).read_text()
    )
    accounting.check()
    # No sample-replicate is dropped any more: the induced cultures carry their dose.
    assert accounting.dropped_records == 0
    by_rule = {rule.rule: rule for rule in accounting.rules}
    assert by_rule["protein_key_is_not_a_locus_of_the_pinned_assembly"].items == [
        PROTEOME_UNRESOLVED
    ]
    assert by_rule["protein_key_merges_two_accessions"].items == [PROTEOME_MERGED]
    assert set(by_rule) == {
        "protein_key_is_not_a_locus_of_the_pinned_assembly",
        "protein_key_merges_two_accessions",
    }
    assert accounting.reconciliation is not None
    assert accounting.reconciliation.resolved_fraction >= 0.94
    assert len(accounting.notes) == 8 + len(
        json.loads(
            Path(
                osp.join(built_proteome.root, "preprocess/panel_proofs.json")
            ).read_text()
        )
    )


def _synthetic_key_set_sizes(built_proteome: Any) -> tuple[int, ...]:
    """The fixture's own per-record protein key-set sizes, in record order."""
    sizes: list[int] = []
    for index in range(len(built_proteome)):
        experiment = built_proteome[index]["experiment"]
        dumped = experiment if isinstance(experiment, dict) else experiment.model_dump()
        sizes.append(len(dumped["phenotype"]["protein_abundance"]))
    return tuple(sizes)


def test_both_loaders_pass_their_full_level_batteries_on_the_synthetic_build(
    built_titer: Any,
    built_proteome: Any,
    synthetic_mirror: Path,
    synthetic_kt2440: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L0 to L4 hold on the fixture, both cross-source joins included.

    The module's record and overlap counts are pinned to the real released bytes, so
    the fixture's own shape is patched over them; everything else, including the two
    L4 joins against the synthetic workbooks, is the code the real stores run. The
    fixture's one six-replicate construct is what reconciles its strain count, and its
    filler construct is released under a name no single tag matches, so the oracle
    joins the five single-guide targets plus the six-replicate one.
    """
    monkeypatch.setattr(c25, "bacterial_genome", lambda *a, **k: synthetic_kt2440)
    monkeypatch.setattr(c25, "EXPECTED_TITER_RECORDS", len(built_titer))
    monkeypatch.setattr(c25, "EXPECTED_PROTEOME_RECORDS", len(built_proteome))
    monkeypatch.setattr(
        c25, "PROTEOME_KEY_SET_SIZES", _synthetic_key_set_sizes(built_proteome)
    )
    monkeypatch.setattr(
        c25,
        "EXPECTED_CRISPRI_TITER_RECORDS",
        len(built_titer) - SYNTHETIC_PANEL_TITER_RECORDS,
    )
    monkeypatch.setattr(
        c25,
        "PAPER_STRAIN_COUNT",
        (len(built_titer) - SYNTHETIC_PANEL_TITER_RECORDS)
        // int(c25.N_REPLICATES.value),
    )
    # The per-genotype replicate-group histograms and the duplicate-key count are
    # measured on the REAL workbook (#776), so the fixture's own are patched over them.
    monkeypatch.setattr(
        c25,
        "CAMPAIGN_REPLICATE_GROUP_SIZES",
        _synthetic_group_sizes(built_titer, campaign=True),
    )
    monkeypatch.setattr(
        c25,
        "PANEL_REPLICATE_GROUP_SIZES",
        _synthetic_group_sizes(built_titer, campaign=False),
    )
    monkeypatch.setattr(
        c25, "TITER_DUPLICATED_REPLICATE_KEYS", _synthetic_duplicated_keys(built_titer)
    )
    monkeypatch.setattr(
        c25,
        "PROTEOME_REPLICATE_GROUP_SIZES",
        _synthetic_group_sizes(built_proteome, campaign=None),
    )
    monkeypatch.setattr(c25, "SI_TARGET_OVERLAP", len(SINGLE_GUIDE_TARGETS) + 1)
    monkeypatch.setattr(
        c25, "OFFTARGET_SHARED_REFERENCE_RECORDS", (1 + 1 + len(OFFTARGET_SAMPLES)) * 3
    )
    monkeypatch.setattr(
        c25,
        "KO_ARRAY_RESULT",
        c25.KO_ARRAY_RESULT.model_copy(
            update={
                "value": {
                    KO_ARRAY_PROSE_LINE: sum(KO_ARRAY_PROSE_TITERS)
                    / len(KO_ARRAY_PROSE_TITERS),
                    "PP_0528_PP_0815": sum(
                        _figure_4b_values(_titer_rows(), "PP_0528_PP_0815", 2)
                    )
                    / 3,
                }
            }
        ),
    )
    # `verify_build` reads each store with its own reader, and LMDB refuses a second
    # open of one environment in a process, so both builders hand their handle back
    # before the batteries run.
    built_titer.close_lmdb()
    built_proteome.close_lmdb()
    families: tuple[tuple[str, c25.Family], ...] = (
        (built_titer.root, "titer"),
        (built_proteome.root, "proteome"),
    )
    for root, family in families:
        report = c25.verify_build(root, str(synthetic_mirror), family=family)
        assert report.passed, [
            (r.level, r.name, r.message) for r in report.results if not r.passed
        ]
        assert report.levels_covered == {
            Level.L0,
            Level.L1,
            Level.L2,
            Level.L3,
            Level.L4,
        }
        written = VerificationReport.model_validate_json(
            Path(root, "preprocess/verification_report.json").read_text()
        )
        assert written.results == report.results


def test_the_titer_l4_refuses_an_oracle_overlap_that_is_not_the_pinned_one(
    built_titer: Any, synthetic_mirror: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The join is pinned, so a target that stops joining stops the report."""
    from torchcell.verification.runners import load_records

    monkeypatch.setattr(c25, "SI_TARGET_OVERLAP", len(SINGLE_GUIDE_TARGETS) + 2)
    with pytest.raises(AssertionError, match="targets join a single-guide record"):
        c25._l4_titer_vs_supplementary_data_1(
            load_records(built_titer.root), str(synthetic_mirror)
        )


def test_the_proteome_l4_refuses_a_stored_protein_the_sheet_does_not_carry(
    built_proteome: Any,
    synthetic_mirror: Path,
    synthetic_kt2440: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A store that drifted from its source is caught per protein, never averaged over."""
    from torchcell.verification.runners import load_records

    monkeypatch.setattr(c25, "bacterial_genome", lambda *a, **k: synthetic_kt2440)
    records = load_records(built_proteome.root)
    for record in records:
        record["experiment"]["phenotype"]["protein_abundance"]["PP_9999"] = 1.0
    with pytest.raises(AssertionError, match="are not in the released sheet"):
        c25._l4_proteome_vs_released_sheet(records, str(synthetic_mirror))


def test_the_titer_battery_fails_a_store_that_fabricated_a_standard_error(
    built_titer: Any, synthetic_mirror: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A per-culture record has no dispersion, and three rules say so (#776).

    Since every record is ONE culture, the failure to catch is no longer a wrong SE but
    a FABRICATED one: a standard error with no released uncertainty behind it. The SE
    identity catches it as "titer_se without an uncertainty", and the two per-replicate
    conventions catch it because a labelled single culture must store neither. Nothing
    else may fail: the counts, the partition and the cross-source joins read other
    fields.
    """
    from torchcell.verification.runners import load_records

    monkeypatch.setattr(c25, "EXPECTED_TITER_RECORDS", len(built_titer))
    monkeypatch.setattr(
        c25,
        "EXPECTED_CRISPRI_TITER_RECORDS",
        len(built_titer) - SYNTHETIC_PANEL_TITER_RECORDS,
    )
    monkeypatch.setattr(
        c25,
        "PAPER_STRAIN_COUNT",
        (len(built_titer) - SYNTHETIC_PANEL_TITER_RECORDS)
        // int(c25.N_REPLICATES.value),
    )
    # The per-genotype replicate-group histograms and the duplicate-key count are
    # measured on the REAL workbook (#776), so the fixture's own are patched over them.
    monkeypatch.setattr(
        c25,
        "CAMPAIGN_REPLICATE_GROUP_SIZES",
        _synthetic_group_sizes(built_titer, campaign=True),
    )
    monkeypatch.setattr(
        c25,
        "PANEL_REPLICATE_GROUP_SIZES",
        _synthetic_group_sizes(built_titer, campaign=False),
    )
    monkeypatch.setattr(
        c25, "TITER_DUPLICATED_REPLICATE_KEYS", _synthetic_duplicated_keys(built_titer)
    )
    monkeypatch.setattr(c25, "SI_TARGET_OVERLAP", len(SINGLE_GUIDE_TARGETS) + 1)
    monkeypatch.setattr(
        c25, "OFFTARGET_SHARED_REFERENCE_RECORDS", (1 + 1 + len(OFFTARGET_SAMPLES)) * 3
    )
    monkeypatch.setattr(
        c25,
        "KO_ARRAY_RESULT",
        c25.KO_ARRAY_RESULT.model_copy(
            update={
                "value": {
                    KO_ARRAY_PROSE_LINE: sum(KO_ARRAY_PROSE_TITERS)
                    / len(KO_ARRAY_PROSE_TITERS),
                    "PP_0528_PP_0815": sum(
                        _figure_4b_values(_titer_rows(), "PP_0528_PP_0815", 2)
                    )
                    / 3,
                }
            }
        ),
    )
    # ``len`` and the group-size helpers above read the store through the dataset's own
    # handle, and LMDB refuses a second open of one environment in a process, so the
    # handle goes back before ``load_records`` opens its own.
    built_titer.close_lmdb()
    records = load_records(built_titer.root)
    records[0]["experiment"]["phenotype"]["titer_se"] = 99.0
    report = c25.titer_report(records, str(synthetic_mirror))
    broken = [r for r in report.results if not r.passed]
    assert [r.name for r in broken] == [
        "se_is_the_uncertainty_over_sqrt_n",
        "replicate_id_names_one_replicate",
        "records_are_cultures_in_the_released_replicate_groups",
    ]
    assert broken[0].details["worst"][0] == {
        "index": 0,
        "reason": "titer_se without an uncertainty",
    }


# --- the build-time refusals, each driven by a doctored workbook ----------- #
def _doctor(
    data_root: Path, mutate: Any, monkeypatch: pytest.MonkeyPatch | None = None
) -> None:
    """Rewrite the deposited Source Data workbook through ``mutate``, re-pinning it.

    With ``monkeypatch``, the code-release export is rewritten from the mutated
    workbook and re-pinned too, which a mutation of either overexpression sheet needs:
    the build proves the export is that sheet before it reads anything else.
    """
    path = c25.raw_mirror_dir(str(data_root)) / c25.SOURCE_DATA_REL
    book = openpyxl.load_workbook(path)
    mutate(book)
    book.save(path)
    digests = {c25.SOURCE_DATA_REL: _sha256_bytes(path)}
    if monkeypatch is not None:
        digests.update(_write_code_release(c25.raw_mirror_dir(str(data_root)), path))
        monkeypatch.setattr(
            c25,
            "CODE_RELEASE_FILES",
            {
                path_in_repo: (relpath, role, digests[relpath])
                for path_in_repo, (relpath, role, _) in c25.CODE_RELEASE_FILES.items()
            },
        )
        monkeypatch.setattr(
            c25,
            "UNIT_SOURCE_PINS",
            tuple(
                (relpath, name, digests[relpath])
                for relpath, name, _ in c25.UNIT_SOURCE_PINS
            ),
        )
    manifest = c25.load_manifest(str(data_root))
    for record in manifest.files:
        if record.path in digests:
            record.sha256 = digests[record.path]
            assert record.retrieval is not None
            record.retrieval.sha256 = digests[record.path]
    (c25.raw_mirror_dir(str(data_root)) / "manifest.json").write_text(
        manifest.model_dump_json(indent=2)
    )


@pytest.mark.parametrize(
    "mutate,message",
    [
        (
            lambda book: book[c25.SHEET_CONTROLS].delete_rows(2),
            "control cultures in Figure 4b",
        ),
        (
            lambda book: book[c25.SHEET_TITER].cell(row=2, column=2, value=3),
            "control cultures; the Fig. 2 caption states",
        ),
        (
            lambda book: book[c25.SHEET_CONTROLS].cell(row=2, column=3, value=1.0),
            "control titers disagree by",
        ),
        (
            lambda book: book[c25.SHEET_TARGET_MEANS].cell(row=2, column=4, value=1.0),
            "per-target means disagree",
        ),
    ],
    ids=[
        "control-row-count",
        "control-count-vs-caption",
        "control-value",
        "target-mean",
    ],
)
def test_the_build_refuses_a_workbook_whose_cross_source_checks_fail(
    synthetic_mirror: Path,
    synthetic_kt2440: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutate: Any,
    message: str,
) -> None:
    """Each assertion in `process` is reachable and names what disagreed."""
    _doctor(synthetic_mirror, mutate)
    monkeypatch.setattr(
        c25,
        "SOURCE_DATA_SHA256",
        _sha256_bytes(c25.raw_mirror_dir(str(synthetic_mirror)) / c25.SOURCE_DATA_REL),
    )
    with pytest.raises(RuntimeError, match=message):
        c25.IsoprenolTiterCarruthers2025Dataset(
            root=str(tmp_path / "refused"), pputida_genome=synthetic_kt2440
        )


def test_the_build_refuses_a_guide_target_that_does_not_resolve(
    synthetic_mirror: Path,
    synthetic_kt2440: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stated 1.0 threshold stops the build; no record is dropped to pass it.

    The renamed construct is a LATER-cycle one, so the DBTL0 per-target oracles still
    join and the reconciliation threshold is the check that fires.
    """
    doomed = COMBINATION_CONSTRUCTS[5][0]
    renamed = doomed.replace("PP_1593", "PP_9999")

    def rename(book: Any) -> None:
        sheet = book[c25.SHEET_TITER]
        alt = book[c25.SHEET_TITER_ALT]
        for row in range(2, sheet.max_row + 1):
            value = str(sheet.cell(row=row, column=1).value)
            if value.startswith(f"{doomed}-R"):
                swapped = value.replace(doomed, renamed)
                sheet.cell(row=row, column=1, value=swapped)
                alt.cell(row=row, column=1, value=swapped)

    _doctor(synthetic_mirror, rename)
    monkeypatch.setattr(
        c25,
        "SOURCE_DATA_SHA256",
        _sha256_bytes(c25.raw_mirror_dir(str(synthetic_mirror)) / c25.SOURCE_DATA_REL),
    )
    with pytest.raises(LocusTagResolutionError, match="resolve to pputida_KT2440"):
        c25.IsoprenolTiterCarruthers2025Dataset(
            root=str(tmp_path / "refused"), pputida_genome=synthetic_kt2440
        )


def test_the_build_refuses_a_missing_mirror_file(
    synthetic_mirror: Path, synthetic_kt2440: Any, tmp_path: Path
) -> None:
    """A mirror the manifest pins but the disk lacks is named, not skipped."""
    path = c25.raw_mirror_dir(str(synthetic_mirror)) / c25.TARGETS_REL
    path.rename(path.with_suffix(".moved"))
    with pytest.raises(RuntimeError, match="required raw artifact missing from mirror"):
        c25.IsoprenolTiterCarruthers2025Dataset(
            root=str(tmp_path / "refused"), pputida_genome=synthetic_kt2440
        )


def test_the_proteome_build_refuses_a_sheet_with_no_non_targeting_reference(
    synthetic_mirror: Path,
    synthetic_kt2440: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the control sample there is no reference profile to key records to."""

    def drop_reference(book: Any) -> None:
        sheet = book[c25.SHEET_PROTEOME]
        for row in range(sheet.max_row, 1, -1):
            if sheet.cell(row=row, column=5).value == c25.PROTEOME_REFERENCE_SAMPLE:
                sheet.delete_rows(row)

    _doctor(synthetic_mirror, drop_reference)
    monkeypatch.setattr(
        c25,
        "SOURCE_DATA_SHA256",
        _sha256_bytes(c25.raw_mirror_dir(str(synthetic_mirror)) / c25.SOURCE_DATA_REL),
    )
    with pytest.raises(RuntimeError, match="is not in the released matrix"):
        c25.ProteomeCarruthers2025Dataset(
            root=str(tmp_path / "refused"), pputida_genome=synthetic_kt2440
        )


def test_the_proteome_genotype_refuses_a_sample_name_of_no_known_form() -> None:
    """A sample the released naming does not cover cannot be keyed to a genotype."""
    dataset = c25.ProteomeCarruthers2025Dataset.__new__(
        c25.ProteomeCarruthers2025Dataset
    )
    deletion = DeletionStrainPerturbation(
        systematic_gene_name="PP_0815",
        perturbed_gene_name="PP_0815",
        gene_namespace="pputida_kt2440_locus_tag",
    )
    with pytest.raises(RuntimeError, match="is neither the non-targeting control"):
        dataset._genotype(
            "JBEI_mystery_48hr", c25.pathway_perturbations(), deletion, {}
        )


def test_a_loader_opens_the_genome_itself_when_nothing_injects_one(
    synthetic_kt2440: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A direct run falls back to `bacterial_genome`; the build entry points inject."""
    calls: list[tuple[str, str]] = []

    def fake(host: str, strain: str, *args: Any, **kwargs: Any) -> Any:
        calls.append((host, strain))
        return synthetic_kt2440

    monkeypatch.setattr(c25, "bacterial_genome", fake)
    dataset = c25.IsoprenolTiterCarruthers2025Dataset.__new__(
        c25.IsoprenolTiterCarruthers2025Dataset
    )
    dataset.pputida_genome = None
    assert dataset._genome() is synthetic_kt2440
    assert calls == [("pputida", "KT2440")]
    assert dataset._genome() is synthetic_kt2440
    assert len(calls) == 1


def test_both_loaders_refuse_the_interface_they_do_not_implement(
    synthetic_mirror: Path, synthetic_kt2440: Any, tmp_path: Path
) -> None:
    """`create_experiment` is inline in `process`, and `preprocess_raw` is a no-op."""
    dataset = c25.IsoprenolTiterCarruthers2025Dataset(
        root=str(tmp_path / "iface"), pputida_genome=synthetic_kt2440
    )
    frame = pd.DataFrame({"a": [1]})
    assert dataset.preprocess_raw(frame) is frame
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()
    proteome = c25.ProteomeCarruthers2025Dataset(
        root=str(tmp_path / "iface_proteome"), pputida_genome=synthetic_kt2440
    )
    assert proteome.preprocess_raw(frame) is frame
    with pytest.raises(NotImplementedError):
        proteome.create_experiment()


def test_main_builds_all_three_families_and_prints_their_accounting(
    synthetic_mirror: Path,
    synthetic_kt2440: Any,
    campaign_patches: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The module's interactive entry point, over the synthetic mirror."""
    monkeypatch.setattr(c25, "bacterial_genome", lambda *a, **k: synthetic_kt2440)
    monkeypatch.setattr(c25, "load_dotenv", lambda *a, **k: None, raising=False)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "main_root"))
    (tmp_path / "main_root").mkdir()
    for relative in (c25.RAW_DIR_REL,):
        shutil.copytree(
            c25.raw_mirror_dir(str(synthetic_mirror)), tmp_path / "main_root" / relative
        )
    c25.main()
    out = capsys.readouterr().out
    assert "IsoprenolTiterCarruthers2025Dataset: len =" in out
    assert "ProteomeCarruthers2025Dataset: len =" in out
    assert (
        "CampaignProteomeCarruthers2025Dataset: len = "
        f"{_synthetic_campaign_cultures()}" in out
    )
    assert "ProteomeFoldChangeCarruthers2025Dataset: len =" in out
    # The titer, proteome and campaign families drop no RECORD (the campaign drops
    # accessions and the proteome protein keys); the fold-change family drops its own
    # unsourced contrasts and the refused heatmap columns.
    assert out.count('"dropped_records": 0') == 3
    fold_change_dropped = len(FOLD_CHANGE_UNSOURCED) + len(BEST_ARRAY_HEATMAP_STRAINS)
    assert out.count(f'"dropped_records": {fold_change_dropped}') == 1


# --- the four Source Data panels: parsers, proofs and refusals ------------- #
def test_a_locus_designation_expands_to_the_inclusive_range_it_names() -> None:
    """``PP_0812-15`` is four loci; a bare tag is itself; a bad range refuses."""
    assert c25.expand_locus_designation("PP_0815") == ("PP_0815",)
    assert c25.expand_locus_designation("PP_0812-15") == (
        "PP_0812",
        "PP_0813",
        "PP_0814",
        "PP_0815",
    )
    with pytest.raises(RuntimeError, match="does not ascend"):
        c25.expand_locus_designation("PP_0815-12")
    with pytest.raises(RuntimeError, match="neither a PP_ locus tag nor"):
        c25.expand_locus_designation("PP_0812-0815")


def test_a_ko_array_line_splits_into_its_deletions_and_its_knockdowns() -> None:
    """Both released shapes parse, and anything else refuses rather than guessing."""
    assert c25.parse_ko_array_line("PP_0812-15_KO") == (("PP_0812-15",), ())
    assert c25.parse_ko_array_line("PP_0368_PP_0812-15_KO with PP_0528_PP_0815") == (
        ("PP_0368", "PP_0812-15"),
        ("PP_0528", "PP_0815"),
    )
    with pytest.raises(RuntimeError, match="is neither '<designations>_KO'"):
        c25.parse_ko_array_line("PP_0815")
    with pytest.raises(RuntimeError, match="is not PP_ designations joined"):
        c25.parse_ko_array_line("PP_0368-and-PP_0815_KO")


def test_the_partition_proof_refuses_a_reexport_that_is_no_longer_stored() -> None:
    """A ``CRISPRi`` culture missing from ``Figure 4b`` means the sheets diverged."""
    with pytest.raises(RuntimeError, match="are NOT Figure 4b values"):
        c25._assert_panel_partition(
            reexported={c25.SHEET_KO_PANEL: [1.0, 2.0]}, novel={}, stored={1.0}
        )


def test_the_partition_proof_refuses_a_new_culture_that_is_already_stored() -> None:
    """A KO culture that matches a stored titer would store one measurement twice."""
    with pytest.raises(RuntimeError, match="would store a titer twice"):
        c25._assert_panel_partition(
            reexported={}, novel={c25.SHEET_OFFTARGET_TITER: [5.0]}, stored={5.0}
        )


def _ko_panel_row(background: str, arm: Any, titer: float) -> Any:
    return c25.KoPanelRow(background=background, arm=arm, titer_mg_per_l=titer)


def test_the_ko_panel_refuses_a_multi_gene_background_with_no_sourced_sgrna() -> None:
    """A new multi-gene KO background stops the build instead of getting a guess."""
    rows = [
        _ko_panel_row("PP_0812-13", arm, value)
        for arm, value in ((c25.ARM_KO_TARGET, 1.0), (c25.ARM_KO_NONTARGET, 2.0))
    ]
    with pytest.raises(RuntimeError, match="KO_MULTI_GENE_GUIDE must gain a sourced"):
        c25._ko_panel_groups(rows)


def test_the_ko_panel_refuses_a_background_that_is_not_a_pair() -> None:
    """The panel is pairs: a Target arm with no Non-target arm has no reference."""
    with pytest.raises(RuntimeError, match="the panel is pairs"):
        c25._ko_panel_groups([_ko_panel_row("PP_0815", c25.ARM_KO_TARGET, 1.0)])


def test_the_ko_panel_names_the_deleted_gene_as_its_own_target_sgrna() -> None:
    """A single-gene background's Target arm knocks down the gene it deleted."""
    rows = [
        _ko_panel_row("PP_0815", c25.ARM_KO_TARGET, 1.0),
        _ko_panel_row("PP_0815", c25.ARM_KO_NONTARGET, 2.0),
    ]
    records, references, proofs = c25._ko_panel_groups(rows)
    assert [(r.deletions, r.knockdowns) for r in records] == [
        (("PP_0815",), ("PP_0815",))
    ]
    assert references[0].key == "non_target:PP_0815"
    assert references[0].titers_mg_per_l == (2.0,)
    assert proofs == []


def _ko_array_row(line: str, arm: Any, replicate: str, titer: float) -> Any:
    return c25.KoArrayRow(
        line_name=line, arm=arm, replicate=replicate, titer_mg_per_l=titer
    )


def test_the_ko_array_panel_refuses_a_control_that_is_not_a_stored_cycle_culture() -> (
    None
):
    """The panel's reference must BE the stored per-cycle one, not a copy of part of it."""
    rows = [_ko_array_row(c25.KO_ARRAY_CONTROL_LINE, c25.ARM_CRISPRI, "R1", 7.0)]
    with pytest.raises(RuntimeError, match="are not DBTL6 control titers"):
        c25._ko_array_groups(rows, {c25.KO_ARRAY_CONTROL_CYCLE: [1.0, 2.0]})


def test_the_ko_array_panel_refuses_a_missing_control_row() -> None:
    """With no control row the records have no reference to point at."""
    with pytest.raises(RuntimeError, match="has no 'Control' / 'CRISPRi' row"):
        c25._ko_array_groups([], {c25.KO_ARRAY_CONTROL_CYCLE: [1.0]})


def test_the_ko_array_panel_refuses_an_arm_its_line_name_contradicts() -> None:
    """A ``KO Only`` line that parses to a knockdown is a mislabeled release."""
    rows = [
        _ko_array_row(c25.KO_ARRAY_CONTROL_LINE, c25.ARM_CRISPRI, "R1", 1.0),
        _ko_array_row("PP_0812-15_KO with PP_0815", c25.ARM_KO_ONLY, "R1", 9.0),
    ]
    with pytest.raises(RuntimeError, match="but parses to 1 knockdowns"):
        c25._ko_array_groups(rows, {c25.KO_ARRAY_CONTROL_CYCLE: [1.0]})


def _offtarget_reference(values: tuple[float, ...]) -> Any:
    return c25.PanelTiterReference(
        key=f"non_target:{c25.PROTEOME_BACKGROUND_DELETION}",
        sheets=(c25.SHEET_KO_PANEL,),
        group=f"{c25.PROTEOME_BACKGROUND_DELETION}/{c25.ARM_KO_NONTARGET}",
        titers_mg_per_l=values,
        note="the fixture's non-targeting arm",
    )


def _offtarget_rows(pairs: tuple[tuple[str, float], ...]) -> list[Any]:
    """The released rows, each with its own replicate label as the sheet prints one."""
    seen: Counter[str] = Counter()
    rows: list[Any] = []
    for sample, value in pairs:
        seen[sample] += 1
        rows.append(
            c25.OffTargetTiterRow(
                sample=sample, replicate=f"R{seen[sample]}", titer_mg_per_l=value
            )
        )
    return rows


def test_the_off_target_panel_refuses_a_reference_that_is_not_bit_identical() -> None:
    """The documented deduplication is asserted, not assumed."""
    rows = _offtarget_rows(
        ((c25.OFFTARGET_REFERENCE_SAMPLE, 1.0), (c25.OFFTARGET_TARGET_SAMPLE, 2.0))
    )
    with pytest.raises(RuntimeError, match="is not bit-identical to Figure 6a"):
        c25._offtarget_groups(rows, _offtarget_reference((9.0,)), [2.0])


def test_the_off_target_panel_refuses_a_changed_target_disagreement() -> None:
    """Two triplicates sharing no value, or two, is a different finding to re-decide."""
    rows = _offtarget_rows(
        ((c25.OFFTARGET_REFERENCE_SAMPLE, 1.0), (c25.OFFTARGET_TARGET_SAMPLE, 2.0))
    )
    with pytest.raises(RuntimeError, match="share 0 values, not the 1 this loader"):
        c25._offtarget_groups(rows, _offtarget_reference((1.0,)), [5.0])


def test_the_off_target_panel_refuses_a_sample_it_cannot_read() -> None:
    """An off-target sample must be a locus tag with an optional culture index."""
    rows = _offtarget_rows(
        (
            (c25.OFFTARGET_REFERENCE_SAMPLE, 1.0),
            (c25.OFFTARGET_TARGET_SAMPLE, 2.0),
            ("PP_0378_extra_suffix", 3.0),
        )
    )
    with pytest.raises(RuntimeError, match="nor a PP_xxxx\\[_n\\] off-target"):
        c25._offtarget_groups(rows, _offtarget_reference((1.0,)), [2.0])


def test_the_off_target_panel_refuses_a_changed_candidate_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The screened gene count is Supplementary Table 1's, and it is checked."""
    rows = _offtarget_rows(
        (
            (c25.OFFTARGET_REFERENCE_SAMPLE, 1.0),
            (c25.OFFTARGET_TARGET_SAMPLE, 2.0),
            ("PP_0378", 3.0),
        )
    )
    monkeypatch.setattr(c25, "OFFTARGET_CANDIDATE_TARGETS", 14)
    with pytest.raises(RuntimeError, match="screens 1 distinct off-target genes"):
        c25._offtarget_groups(rows, _offtarget_reference((1.0,)), [2.0])


def test_the_off_target_panel_shares_one_reference_and_keeps_both_triplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The dedup and the disagreement, on the arms the release actually ships."""
    monkeypatch.setattr(c25, "OFFTARGET_CANDIDATE_TARGETS", 1)
    non_target = (293.9713, 298.0681, 309.4453)
    ko_target = [422.4448, 464.3335, 495.3173]
    rows = _offtarget_rows(
        tuple((c25.OFFTARGET_REFERENCE_SAMPLE, value) for value in non_target)
        + (
            (c25.OFFTARGET_TARGET_SAMPLE, 464.3335),
            (c25.OFFTARGET_TARGET_SAMPLE, 450.0),
        )
        + (("PP_0378", 1.0),)
    )
    records, reference, proofs = c25._offtarget_groups(
        rows, _offtarget_reference(non_target), ko_target
    )
    assert reference.sheets == (c25.SHEET_KO_PANEL, c25.SHEET_OFFTARGET_TITER)
    assert all(record.reference_key == reference.key for record in records)
    target = next(r for r in records if r.group == c25.OFFTARGET_TARGET_SAMPLE)
    assert target.titers_mg_per_l == (464.3335, 450.0)
    assert target.note is not None
    assert "neither triplicate is stored as the other" in target.note
    assert any("1 shared value (464.3335)" in proof for proof in proofs)


def _overexpression_titer_rows(
    levels: tuple[float, ...], labels: tuple[str, ...]
) -> list[Any]:
    rows = [
        c25.OverexpressionTiterRow(
            strain=label,
            replicate=f"R{replicate}",
            inducer_level=level,
            titer_mg_per_l=1.0,
        )
        for label in labels
        for level in levels
        for replicate in (1,)
    ]
    rows.append(
        c25.OverexpressionTiterRow(
            strain=c25.OVEREXPRESSION_CONTROL_STRAIN,
            replicate="R1",
            inducer_level=c25.OVEREXPRESSION_UNINDUCED_LEVEL,
            titer_mg_per_l=2.0,
        )
    )
    return rows


def test_the_overexpression_panel_refuses_a_changed_induction_series() -> None:
    """A level this loader was not written against stops the build."""
    labels = tuple(c25.OVEREXPRESSION_SHEET_LABELS.values())
    rows = _overexpression_titer_rows((0.0, 2000.0), labels)
    with pytest.raises(RuntimeError, match="releases levels"):
        c25._overexpression_titer_groups(rows)


def test_the_overexpression_panel_refuses_a_changed_strain_label() -> None:
    """The two plotting labels are pinned, because the operon map is keyed on them."""
    levels = (c25.OVEREXPRESSION_UNINDUCED_LEVEL, *c25.OVEREXPRESSION_INDUCED_LEVELS)
    rows = _overexpression_titer_rows(levels, ("pSTABL3 (PP_9999)",))
    with pytest.raises(RuntimeError, match="strain labels .* are not the pinned"):
        c25._overexpression_titer_groups(rows)


def test_the_overexpression_panel_keeps_every_level_with_its_dose() -> None:
    """One group per (label, level), each culture labeled with the level it carries."""
    levels = c25.OVEREXPRESSION_LEVELS
    labels = tuple(c25.OVEREXPRESSION_SHEET_LABELS.values())
    records, reference, proofs, drops = c25._overexpression_titer_groups(
        _overexpression_titer_rows(levels, labels)
    )
    assert len(records) == len(labels) * len(levels)
    assert {record.group.split("/")[1] for record in records} == {
        f"{level:g}" for level in levels
    }
    assert all(record.overexpression_environment for record in records)
    assert {record.inducer_level for record in records} == set(levels)
    assert {record.native_copies for record in records} == {
        c25.OVEREXPRESSION_OPERONS["pSTABL1"],
        c25.OVEREXPRESSION_OPERONS["pSTABL2"],
    }
    # Every replicate label carries its level, so no two cultures of one label collide.
    labelled = [
        replicate_id for record in records for replicate_id in record.replicate_ids
    ]
    assert len(set(labelled)) == len(labelled) == len(labels) * len(levels)
    assert reference.key == "overexpression_control"
    assert drops == []
    assert any("no culture of this panel is dropped" in proof for proof in proofs)


def test_the_inducer_unit_is_quoted_from_the_mirrored_code_release() -> None:
    """The unit is a verbatim line of a sha256-pinned file, not a loader's assumption."""
    unit = c25.INDUCER_UNIT
    relpath, _, digest = c25.CODE_RELEASE_FILES[c25.CODE_FIG_S12_NB]
    assert unit.value is ConcentrationUnit.micromolar
    assert unit.quote == (
        'df["Strain_Conc"] = df["Strain"] + ": " + '
        'df["Inducer concentration"].astype(str) + " \u00b5M"'
    )
    assert unit.provenance.source_uri == relpath
    assert unit.provenance.sha256 == digest
    assert unit.provenance.page == c25.CODE_FIG_S12_NB
    method = str(unit.provenance.method)
    assert c25.CODE_COMMIT in method
    assert c25.CODE_ZENODO_DOI in method


def test_every_code_release_record_names_its_file_in_the_pinned_commit(
    synthetic_mirror: Path,
) -> None:
    """Nine git_repository records, each re-runnable for exactly those bytes."""
    manifest = c25.load_manifest(str(synthetic_mirror))
    code = {
        record.path: record
        for record in manifest.files
        if record.path.startswith(f"{c25.CODE_DIR_REL}/")
    }
    assert len(code) == len(c25.CODE_RELEASE_FILES) == 9
    by_relpath = {
        relpath: path_in_repo
        for path_in_repo, (relpath, _, _) in c25.CODE_RELEASE_FILES.items()
    }
    for relpath, record in code.items():
        assert record.retrieval is not None
        assert record.retrieval.method is RetrievalMethod.git_repository
        assert record.retrieval.retriever == (
            "torchcell.literature.retrieve.git_repository"
        )
        assert record.retrieval.params["repo"] == c25.CODE_REPO
        assert record.retrieval.params["commit"] == c25.CODE_COMMIT
        assert record.retrieval.params["path_in_repo"] == by_relpath[relpath]
        assert record.retrieval.sha256 == record.sha256
        assert record.original_filename == by_relpath[relpath]


def test_the_unit_proof_refuses_a_notebook_that_lost_the_unit_line(
    synthetic_mirror: Path, tmp_path: Path
) -> None:
    """The quote is re-read from the bytes, so a notebook without it stops the build."""
    raw = tmp_path / "raw_without_the_line"
    raw.mkdir()
    mirror = c25.raw_mirror_dir(str(synthetic_mirror))
    shutil.copy2(mirror / c25.SOURCE_DATA_REL, raw / c25.SOURCE_DATA_FILENAME)
    for _, name, _ in c25.UNIT_SOURCE_PINS:
        shutil.copy2(mirror / c25.CODE_DIR_REL / name, raw / name)
    assert c25.assert_overexpression_unit_source(str(raw))
    notebook = raw / osp.basename(c25.CODE_RELEASE_FILES[c25.CODE_FIG_S12_NB][0])
    content = json.loads(notebook.read_text())
    content["cells"] = content["cells"][:-1]
    notebook.write_text(json.dumps(content))
    with pytest.raises(RuntimeError, match="carries the unit line in 3 of its"):
        c25.assert_overexpression_unit_source(str(raw))


def test_the_unit_proof_refuses_an_export_that_is_not_the_released_sheet(
    synthetic_mirror: Path, tmp_path: Path
) -> None:
    """The unit is only a statement about these numbers if the export IS the sheet."""
    raw = tmp_path / "raw_with_a_changed_export"
    raw.mkdir()
    mirror = c25.raw_mirror_dir(str(synthetic_mirror))
    shutil.copy2(mirror / c25.SOURCE_DATA_REL, raw / c25.SOURCE_DATA_FILENAME)
    for _, name, _ in c25.UNIT_SOURCE_PINS:
        shutil.copy2(mirror / c25.CODE_DIR_REL / name, raw / name)
    table = raw / osp.basename(
        c25.CODE_RELEASE_FILES[c25.CODE_PSTABL_TITER["pSTABL1"]][0]
    )
    rows = table.read_text().splitlines()
    rows[1] = rows[1].rsplit(",", 1)[0] + ",999999.0"
    table.write_text("\n".join(rows) + "\n")
    with pytest.raises(RuntimeError, match="code-release export differ in"):
        c25.assert_overexpression_unit_source(str(raw))


def test_the_overexpression_panel_refuses_an_inducer_level_off_the_series() -> None:
    """An environment is built only for a level the release prints."""
    with pytest.raises(RuntimeError, match="is not one of the released"):
        c25.overexpression_environment(7.5)


def _compound(perturbation: Any) -> Any:
    """The typed ``Compound`` of a small-molecule environment perturbation."""
    assert isinstance(perturbation, SmallMoleculePerturbation)
    return perturbation.compound


def _dose(perturbation: Any) -> Any:
    """The typed ``Concentration`` of a small-molecule environment perturbation."""
    assert isinstance(perturbation, SmallMoleculePerturbation)
    return perturbation.concentration


def test_the_uninduced_environment_carries_no_inducer_and_an_induced_one_does() -> None:
    """At level 0 no dose is invented; above it the dose is the released number."""
    uninduced = c25.overexpression_environment()
    induced = c25.overexpression_environment(250.0)
    assert [_compound(p).name for p in uninduced.perturbations] == ["L-arabinose"]
    assert [_compound(p).name for p in induced.perturbations] == [
        "L-arabinose",
        str(c25.INDUCER_COMPOUND.value),
    ]
    dose = _dose(induced.perturbations[-1])
    assert (dose.value, dose.unit) == (250.0, c25.INDUCER_UNIT.value)
    # The inducer the Methods name has no curated identity row, so its InChIKey is a
    # typed gap rather than a guess.
    gaps = {gap.field for gap in _compound(induced.perturbations[-1]).provenance_gaps}
    assert gaps == {"inchikey"}


def _overexpression_proteome_row(
    sample: str, key: str, level: float, description: str, strain: str
) -> Any:
    return c25.OverexpressionProteomeRow(
        sample=sample,
        strain=strain,
        inducer_level=level,
        replicate="R1",
        protein=key,
        accession=f"Q{key}",
        entry_name=f"Q{key}_PSEPK",
        description=description,
        top3_signal=1.0,
    )


def test_the_phn_crosswalk_refuses_a_changed_resolution() -> None:
    """The function-backed crosswalk is asserted, so a swap can never go unnoticed."""
    rows = [
        _overexpression_proteome_row(
            "pSTABL1_Condition_7", key, 0.0, description, "pSTABL1 (PP_2208-09)"
        )
        for key, description in c25.PHN_SHEET_DESCRIPTION.items()
    ]
    with pytest.raises(RuntimeError, match="its FUNCTION puts it at"):
        c25.assert_phn_crosswalk(rows, {"Phnw": "PP_2208", "Phnx": "PP_2209"})


def test_the_phn_crosswalk_refuses_a_corrected_sheet_cell() -> None:
    """If the sheet stops contradicting the assembly, the decision is re-made by hand."""
    rows = [
        _overexpression_proteome_row(
            "pSTABL1_Condition_7", key, 0.0, locus, "pSTABL1 (PP_2208-09)"
        )
        for key, locus in c25.PHN_FUNCTION_CROSSWALK.items()
    ]
    with pytest.raises(RuntimeError, match="not the 'PP_2208' this loader records"):
        c25.assert_phn_crosswalk(rows, dict(c25.PHN_FUNCTION_CROSSWALK))


def test_the_operon_proof_refuses_samples_that_quantify_another_operon() -> None:
    """The overexpressed operon is proved from the proteome of its own samples."""
    rows = [
        _overexpression_proteome_row(
            "pSTABL1_Condition_7", "Phnw", 0.0, "PP_2208", "pSTABL1 (PP_2208-09)"
        )
    ]
    with pytest.raises(RuntimeError, match="samples quantify"):
        c25.assert_overexpression_operons(rows, {"Phnw": "PP_9999"})


def test_the_operon_proof_refuses_a_sample_name_it_cannot_read() -> None:
    """A sample outside the released naming would be silently unattributed."""
    rows = [
        _overexpression_proteome_row(
            "pSTABL1_Round_7", "Phnw", 0.0, "PP_2208", "pSTABL1 (PP_2208-09)"
        )
    ]
    with pytest.raises(RuntimeError, match="is neither '<label>_Condition_<n>'"):
        c25.assert_overexpression_operons(rows, {"Phnw": "PP_2209"})


def test_the_overexpression_proteome_pairs_each_record_with_its_own_control() -> None:
    """Every condition sample is referenced against its own label's Control sample."""
    rows: list[Any] = []
    levels = list(reversed(c25.OVEREXPRESSION_INDUCED_LEVELS)) + [
        c25.OVEREXPRESSION_UNINDUCED_LEVEL
    ]
    for label, keys in (("pSTABL1", ("Phnw",)), ("pSTABL2", ("Pp_2791",))):
        samples = [
            (f"{label}_Condition_{index + 1}", level, f"{label} (x)")
            for index, level in enumerate(levels)
        ]
        samples.append((f"{label}_Control", 0.0, c25.OVEREXPRESSION_CONTROL_STRAIN))
        for sample, level, strain in samples:
            rows.extend(
                _overexpression_proteome_row(sample, key, level, "d", strain)
                for key in keys
            )
    pairs, proofs = c25.overexpression_proteome_samples(rows)
    assert len(pairs) == c25.EXPECTED_OVEREXPRESSION_PROTEOME_SAMPLES
    assert pairs["pSTABL1_Condition_7"] == ("pSTABL1_Control", 0.0)
    assert pairs["pSTABL2_Condition_1"] == ("pSTABL2_Control", 1000.0)
    assert all(control.endswith("_Control") for control, _ in pairs.values())
    assert any("no sample of this panel is dropped" in proof for proof in proofs)


def test_the_overexpression_proteome_refuses_a_sample_with_two_inducer_levels() -> None:
    """One sample is one condition; two levels under one name is unreadable."""
    rows = [
        _overexpression_proteome_row("pSTABL1_Condition_7", "Phnw", 0.0, "d", "s"),
        _overexpression_proteome_row("pSTABL1_Condition_7", "Phnw", 500.0, "d", "s"),
    ]
    with pytest.raises(RuntimeError, match="carries two"):
        c25.overexpression_proteome_samples(rows)


def test_the_overexpression_proteome_refuses_a_control_that_is_induced() -> None:
    """A Control at a nonzero level is not the uninduced reference these records need."""
    rows = [
        _overexpression_proteome_row("pSTABL1_Condition_7", "Phnw", 0.0, "d", "s"),
        _overexpression_proteome_row(
            "pSTABL1_Control", "Phnw", 500.0, "d", c25.OVEREXPRESSION_CONTROL_STRAIN
        ),
    ]
    with pytest.raises(RuntimeError, match="is at inducer level"):
        c25.overexpression_proteome_samples(rows)


def test_the_overexpression_proteome_refuses_a_control_of_the_wrong_strain() -> None:
    """The reference sample must be the RFP control, not another overexpression arm."""
    rows = [
        _overexpression_proteome_row("pSTABL1_Condition_7", "Phnw", 0.0, "d", "s"),
        _overexpression_proteome_row(
            "pSTABL1_Control", "Phnw", 0.0, "d", "pSTABL1 (x)"
        ),
    ]
    with pytest.raises(RuntimeError, match="is strain"):
        c25.overexpression_proteome_samples(rows)


def test_the_overexpression_proteome_refuses_a_missing_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A record with no control sample has no reference, so the build stops."""
    rows = [_overexpression_proteome_row("pSTABL1_Condition_7", "Phnw", 0.0, "d", "s")]
    with pytest.raises(RuntimeError, match="has no 'pSTABL1_Control'"):
        c25.overexpression_proteome_samples(rows)


def test_the_overexpression_cells_refuse_a_repeated_replicate() -> None:
    """A doubled replicate would shrink the standard error the record carries."""
    rows = [
        _overexpression_proteome_row("pSTABL1_Condition_7", "Phnw", 0.0, "d", "s")
        for _ in range(2)
    ]
    with pytest.raises(RuntimeError, match="appears twice"):
        c25._overexpression_cells(rows, "pSTABL1_Condition_7", {"Phnw": "PP_2209"})


def test_the_overexpression_cells_refuse_a_sample_the_sheet_does_not_carry() -> None:
    """An empty aggregation is a lookup error, not an empty record."""
    with pytest.raises(RuntimeError, match="has no rows for sample"):
        c25._overexpression_cells([], "pSTABL1_Condition_7", {})


def test_the_overexpression_environment_gaps_its_endpoint_and_keeps_the_rest() -> None:
    """The one slot the panel's own Methods sentence contradicts is a typed gap."""
    base = c25.production_environment()
    panel = c25.overexpression_environment()
    assert base.duration_hours == 48.0
    assert panel.duration_hours is None
    assert [gap.field for gap in panel.provenance_gaps] == ["duration_hours"]
    assert panel.media == base.media
    assert panel.temperature == base.temperature
    assert panel.culture_format == base.culture_format
    assert len(panel.perturbations) == len(base.perturbations)


def test_a_native_extra_copy_is_a_gene_addition_of_the_host_species() -> None:
    """``source_organism`` is the host's, so the containment gate checks the locus."""
    addition = c25.native_copy_perturbation("PP_2208", "phnX")
    assert addition.perturbation_type == "gene_addition"
    assert addition.is_heterologous is False
    assert addition.source_organism == c25.SPECIES
    assert addition.construct_name is None
    deletion = c25.deletion_perturbation("PP_0815", "PP_0815")
    assert deletion.perturbation_type == "deletion_strain"
    assert deletion.gene_namespace == c25.KT2440_NAMESPACE
    assert deletion.collection is None


def test_the_two_panel_sheets_must_be_one_export_of_one_panel(tmp_path: Path) -> None:
    """``Supplementary Figure 11`` and ``Figure 6a`` are the same rows, and that holds."""
    path = tmp_path / "book.xlsx"
    book = openpyxl.Workbook()
    panel = book.active
    panel.title = c25.SHEET_KO_PANEL
    panel.append(["Strain", "Type", "Titer"])
    panel.append(["PP_0815", c25.ARM_KO_TARGET, 1.0])
    alt = book.create_sheet(c25.SHEET_KO_PANEL_ALT)
    alt.append(["Strain", "Type", "Titer"])
    alt.append(["PP_0815", c25.ARM_KO_TARGET, 2.0])
    book.save(path)
    with pytest.raises(RuntimeError, match="are not the same rows"):
        c25.read_ko_panel_rows(str(path))


def test_each_new_panel_reader_refuses_a_changed_header(tmp_path: Path) -> None:
    """Every panel reader asserts its released header before it reads a value."""
    cases: tuple[tuple[str, Any, str], ...] = (
        (c25.SHEET_KO_ARRAYS, c25.read_ko_array_rows, "header changed"),
        (c25.SHEET_OFFTARGET_TITER, c25.read_offtarget_titer_rows, "header changed"),
        (
            c25.SHEET_OVEREXPRESSION_TITER,
            c25.read_overexpression_titer_rows,
            "header changed",
        ),
        (
            c25.SHEET_OVEREXPRESSION_PROTEOME,
            c25.read_overexpression_proteome_rows,
            "header changed",
        ),
    )
    for sheet, reader, message in cases:
        path = tmp_path / f"{sheet}.xlsx"
        book = openpyxl.Workbook()
        active = book.active
        active.title = sheet
        active.append(["wrong", "header", "cells", "here"])
        active.append([1, 2, 3, 4])
        book.save(path)
        with pytest.raises(RuntimeError, match=message):
            reader(str(path))


def test_the_ko_panel_reader_refuses_a_changed_header(tmp_path: Path) -> None:
    """The KO panel's own header check covers both of its two sheets."""
    path = tmp_path / "ko.xlsx"
    book = openpyxl.Workbook()
    panel = book.active
    panel.title = c25.SHEET_KO_PANEL
    panel.append(["wrong", "header", "cells"])
    panel.append([1, 2, 3])
    alt = book.create_sheet(c25.SHEET_KO_PANEL_ALT)
    alt.append(["wrong", "header", "cells"])
    alt.append([1, 2, 3])
    book.save(path)
    with pytest.raises(RuntimeError, match="header changed"):
        c25.read_ko_panel_rows(str(path))


def test_the_off_target_panel_refuses_a_missing_arm() -> None:
    """Both anchors are required: each one carries one of the two duplications."""
    reference = _offtarget_reference((1.0,))
    with pytest.raises(RuntimeError, match="has no 'Non-Target' arm"):
        c25._offtarget_groups(_offtarget_rows((("PP_0378", 1.0),)), reference, [2.0])
    with pytest.raises(RuntimeError, match="has no 'Target' arm"):
        c25._offtarget_groups(
            _offtarget_rows(((c25.OFFTARGET_REFERENCE_SAMPLE, 1.0),)), reference, [2.0]
        )


def test_the_overexpression_proteome_refuses_a_changed_record_count() -> None:
    """The panel is 14 condition samples on the pinned bytes, and that is asserted."""
    rows = [
        _overexpression_proteome_row("pSTABL1_Condition_7", "Phnw", 0.0, "d", "s"),
        _overexpression_proteome_row(
            "pSTABL1_Control", "Phnw", 0.0, "d", c25.OVEREXPRESSION_CONTROL_STRAIN
        ),
    ]
    with pytest.raises(RuntimeError, match="yields 1 condition samples"):
        c25.overexpression_proteome_samples(rows)


def test_the_proteome_build_refuses_a_panel_key_the_other_sheet_lacks(
    synthetic_mirror: Path,
    synthetic_kt2440: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One protein must key one way across both matrices, so a stray key refuses."""
    _doctor(
        synthetic_mirror,
        lambda book: book[c25.SHEET_OVEREXPRESSION_PROTEOME].cell(
            row=2, column=3, value="Phnz"
        ),
        monkeypatch,
    )
    monkeypatch.setattr(
        c25,
        "SOURCE_DATA_SHA256",
        c25.manifest_sha256(
            c25.load_manifest(str(synthetic_mirror)), c25.SOURCE_DATA_REL
        ),
    )
    with pytest.raises(RuntimeError, match="which Supplementary Figure 13abc does not"):
        c25.ProteomeCarruthers2025Dataset(
            root=str(tmp_path / "refuse" / "proteome"), pputida_genome=synthetic_kt2440
        )


def test_the_prose_l4_refuses_a_genotype_the_store_does_not_hold_uniquely(
    built_titer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sentence names two exact strains; a store without them cannot be joined."""
    from torchcell.verification.runners import load_records

    records = load_records(built_titer.root)
    monkeypatch.setattr(
        c25,
        "KO_ARRAY_RESULT",
        c25.KO_ARRAY_RESULT.model_copy(update={"value": {"PP_9999_PP_9998": 1.0}}),
    )
    with pytest.raises(AssertionError, match="each names one strain"):
        c25._l4_ko_array_titer_vs_results_text(records)


# --------------------------------------------------------------------------- #
# The deposited Dryad campaign proteome: readers, proofs, build and battery.
# --------------------------------------------------------------------------- #
def _campaign_matrix(tmp_path: Path) -> Path:
    """The synthetic matrix on its own, for the reader's refusals."""
    path = tmp_path / c25.DRYAD_TOP3_FILENAME
    _write_campaign_matrix(path)
    return path


def test_read_campaign_proteome_types_every_released_cell(tmp_path: Path) -> None:
    """Cultures, accessions, the blank cells and the one released zero."""
    proteome = c25.read_campaign_proteome(str(_campaign_matrix(tmp_path)))
    cultures = _campaign_cultures()
    assert proteome.accessions == CAMPAIGN_ACCESSIONS
    assert len(proteome.cultures) == len(cultures)
    first = proteome.cultures[0]
    assert (first.construct_name, first.cycle, first.replicate) == (
        cultures[0][0],
        cultures[0][1],
        cultures[0][2],
    )
    assert first.is_control is True
    assert first.titer_mg_per_l == cultures[0][3]
    blanked = sum(
        1
        for construct, cycle, _replicate, _titer in cultures
        if (construct, cycle) == CAMPAIGN_BLANKED_STRAIN
    )
    assert proteome.blank_cells == blanked
    assert proteome.zero_cells == 1
    assert proteome.cells[(0, CAMPAIGN_ZEROED)] == 0.0
    assert (0, CAMPAIGN_BLANKED) in proteome.cells
    # The DBTL6 cultures carry the release's unexplained Line prefix; the loader keys
    # on Line_name, so the construct is the unprefixed one and the cell is recorded.
    prefixed = [
        culture
        for culture in proteome.cultures
        if culture.cycle == CAMPAIGN_PREFIXED_CYCLE
    ]
    assert prefixed
    for culture in prefixed:
        assert culture.line_cell == f"{CAMPAIGN_LINE_PREFIX}{culture.construct_name}"


def test_read_campaign_proteome_refuses_a_changed_leading_header(
    tmp_path: Path,
) -> None:
    """The six key columns are pinned; a renamed one refuses."""
    path = _campaign_matrix(tmp_path)
    frame = pd.read_csv(path)
    frame = frame.rename(columns={"Line_name": "line_name"})
    frame.to_csv(path, index=False)
    with pytest.raises(RuntimeError, match="not"):
        c25.read_campaign_proteome(str(path))


def test_read_campaign_proteome_refuses_a_unit_other_than_the_sourced_one(
    tmp_path: Path,
) -> None:
    """The titer unit comes from the file's own column, and is asserted."""
    path = _campaign_matrix(tmp_path)
    frame = pd.read_csv(path)
    frame.loc[0, "Isoprenol_titer_units"] = "g/L"
    frame.to_csv(path, index=False)
    with pytest.raises(RuntimeError, match="states titer units"):
        c25.read_campaign_proteome(str(path))


def test_read_campaign_proteome_refuses_a_line_name_with_no_replicate(
    tmp_path: Path,
) -> None:
    """Without the ``-R<n>`` suffix there is no culture identity to key on."""
    path = _campaign_matrix(tmp_path)
    frame = pd.read_csv(path)
    frame.loc[0, "Line_name"] = "Control"
    frame.to_csv(path, index=False)
    with pytest.raises(RuntimeError, match="has no -R<n> replicate suffix"):
        c25.read_campaign_proteome(str(path))


def test_read_campaign_proteome_refuses_a_repeated_culture_identity(
    tmp_path: Path,
) -> None:
    """One ``(cycle, construct, replicate)`` is one culture, never two rows."""
    path = _campaign_matrix(tmp_path)
    frame = pd.read_csv(path)
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    frame.to_csv(path, index=False)
    with pytest.raises(RuntimeError, match="appears twice"):
        c25.read_campaign_proteome(str(path))


def test_read_campaign_metadata_reads_the_bom_header_and_refuses_a_missing_column(
    tmp_path: Path,
) -> None:
    """The first header cell is read by position; a dropped column refuses."""
    path = tmp_path / c25.DRYAD_METADATA_FILENAME
    _write_campaign_metadata(path)
    rows = c25.read_campaign_metadata(str(path))
    assert len(rows) == len(_campaign_cultures())
    assert rows[0].cycle == 0
    assert rows[0].genes_targeted is None
    assert rows[0].values == c25.CAMPAIGN_ENVIRONMENT_COLUMNS
    frame = pd.read_csv(path)
    frame = frame.drop(columns=["Media"])
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    with pytest.raises(RuntimeError, match=r"has no columns \['Media'\]"):
        c25.read_campaign_metadata(str(path))


def test_the_campaign_aggregation_excludes_a_blank_and_averages_a_released_zero(
    tmp_path: Path,
) -> None:
    """A blank carries no key; a released 0 is a present measurement."""
    proteome = c25.read_campaign_proteome(str(_campaign_matrix(tmp_path)))
    locus_of = {**CAMPAIGN_AGREEING, CAMPAIGN_DISAGREEING: CAMPAIGN_DISAGREEING_GOA}
    blanked = [
        index
        for index, culture in enumerate(proteome.cultures)
        if (culture.construct_name, culture.cycle) == CAMPAIGN_BLANKED_STRAIN
    ]
    aggregate = c25.aggregate_campaign_profile(
        proteome, blanked, locus_of, label="blanked"
    )
    assert CAMPAIGN_AGREEING[CAMPAIGN_BLANKED] not in aggregate.abundance
    assert set(aggregate.n_replicates.values()) == {len(blanked)}
    zeroed = c25.aggregate_campaign_profile(proteome, [0], locus_of, label="zeroed")
    assert zeroed.abundance[CAMPAIGN_AGREEING[CAMPAIGN_ZEROED]] == 0.0
    assert math.isnan(zeroed.se[CAMPAIGN_AGREEING[CAMPAIGN_ZEROED]])
    assert zeroed.cultures == 1


def test_the_campaign_rows_are_asserted_to_be_percentages(tmp_path: Path) -> None:
    """Every released row sums to 100; a scaled row refuses with both extremes."""
    path = _campaign_matrix(tmp_path)
    proteome = c25.read_campaign_proteome(str(path))
    proof = c25.assert_campaign_rows_are_percentages(proteome)
    assert proof.startswith("L3: all")
    assert "100.0000-100.0000" in proof
    frame = pd.read_csv(path)
    frame.loc[0, CAMPAIGN_UNMAPPED] = 400.0
    frame.to_csv(path, index=False)
    with pytest.raises(RuntimeError, match="so a row sums to 100 within"):
        c25.assert_campaign_rows_are_percentages(c25.read_campaign_proteome(str(path)))


def test_the_campaign_titer_column_is_joined_to_the_source_data_exactly(
    tmp_path: Path, synthetic_mirror: Path
) -> None:
    """Two independent releases of one GC-FID number, so any difference refuses."""
    root = c25.raw_mirror_dir(str(synthetic_mirror))
    proteome = c25.read_campaign_proteome(str(root / c25.DRYAD_TOP3_REL))
    rows = c25.read_titer_rows(str(root / c25.SOURCE_DATA_REL))
    proof = c25.assert_campaign_titers_match_source_data(proteome, rows)
    assert "max |diff| 0.0 mg/L" in proof
    for replicate in CAMPAIGN_MISSING_REPLICATES:
        assert f"{SIX_REPLICATE_CONSTRUCT}-R{replicate} (DBTL0)" in proof
    drifted = [
        culture.model_copy(update={"titer_mg_per_l": culture.titer_mg_per_l + 0.5})
        if index == 0
        else culture
        for index, culture in enumerate(proteome.cultures)
    ]
    with pytest.raises(RuntimeError, match="disagree about a culture titer"):
        c25.assert_campaign_titers_match_source_data(
            proteome.model_copy(update={"cultures": tuple(drifted)}), rows
        )


def test_the_campaign_crosswalk_proof_pins_the_disagreements_by_accession(
    built_campaign: Any, synthetic_mirror: Path, synthetic_kt2440: Any
) -> None:
    """The two routes are compared accession by accession, not under a tolerance."""
    proofs = json.loads(
        Path(
            osp.join(built_campaign.root, "preprocess/campaign_proofs.json")
        ).read_text()
    )
    crosswalk_proof = next(
        proof for proof in proofs if "reach the same locus by the GOA" in proof
    )
    assert f"of the {CAMPAIGN_RESOLVED_ACCESSIONS} accessions" in crosswalk_proof
    assert (
        f"{CAMPAIGN_DISAGREEING} (GOA {CAMPAIGN_DISAGREEING_GOA}, sheet "
        f"{CAMPAIGN_DISAGREEING_SHEET})"
    ) in crosswalk_proof


def test_the_campaign_crosswalk_refuses_a_disagreement_set_that_is_not_pinned(
    tmp_path: Path, synthetic_mirror: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A third disagreement is a new fact about one of the two files, not noise."""
    root = c25.raw_mirror_dir(str(synthetic_mirror))
    proteome = c25.read_campaign_proteome(str(root / c25.DRYAD_TOP3_REL))
    panel_rows = c25.read_proteome_rows(str(root / c25.SOURCE_DATA_REL))
    resolution = resolve_uniprot_accessions(
        _synthetic_crosswalk(), proteome.accessions, label="t"
    )
    panel_locus_of = {**{tag: tag for tag in PROTEOME_TAGS}, PROTEOME_MERGED: "PP_5424"}
    monkeypatch.setattr(c25, "CAMPAIGN_CROSSWALK_SHARED", CAMPAIGN_RESOLVED_ACCESSIONS)
    monkeypatch.setattr(c25, "CAMPAIGN_CROSSWALK_DISAGREEMENTS", {})
    with pytest.raises(RuntimeError, match="not on the measured"):
        c25.assert_campaign_accession_crosswalk(
            proteome, resolution, panel_rows, panel_locus_of
        )
    monkeypatch.setattr(c25, "CAMPAIGN_CROSSWALK_SHARED", 0)
    with pytest.raises(RuntimeError, match="both key"):
        c25.assert_campaign_accession_crosswalk(
            proteome, resolution, panel_rows, panel_locus_of
        )


def test_the_campaign_loader_writes_one_record_per_released_culture(
    built_campaign: Any,
) -> None:
    """One record per non-control CULTURE of the deposit (#776), keyed on its targets."""
    assert len(built_campaign) == _synthetic_campaign_cultures()
    assert built_campaign.raw_file_names == [
        c25.DRYAD_TOP3_FILENAME,
        c25.DRYAD_METADATA_FILENAME,
        c25.DRYAD_README_FILENAME,
        c25.SOURCE_DATA_FILENAME,
        c25.PLASMIDS_FILENAME,
        c25.ARRAYS_FILENAME,
    ]
    strains = pd.read_csv(osp.join(built_campaign.root, "preprocess/strain_cycles.csv"))
    assert len(strains) == _synthetic_campaign_cultures()
    assert set(strains["n_cultures_in_group"]) == {3}
    assert sorted(strains["replicate_id"]) == sorted(
        f"{construct}-R{replicate}"
        for construct, _cycle, replicate, _titer in _campaign_cultures()
        if not construct.startswith(c25.KO_ARRAY_CONTROL_LINE)
    )
    filler = strains.loc[strains["construct"] == FILLER_CONSTRUCT].iloc[0]
    assert filler["n_targets"] == 1
    assert filler["non_targeting_tokens"] == "NT1"
    phenotype_of = built_campaign[0]["experiment"]
    phenotype_of = (
        phenotype_of if isinstance(phenotype_of, dict) else phenotype_of.model_dump()
    )["phenotype"]
    assert set(phenotype_of["n_replicates"].values()) == {1}
    assert phenotype_of["protein_abundance_se"] is None
    record = built_campaign[0]
    experiment = record["experiment"]
    dumped = experiment if isinstance(experiment, dict) else experiment.model_dump()
    phenotype = dumped["phenotype"]
    assert phenotype["measurement_type"] == c25.CAMPAIGN_MEASUREMENT_TYPE
    assert set(phenotype["protein_abundance"]) <= {
        *CAMPAIGN_AGREEING.values(),
        CAMPAIGN_DISAGREEING_GOA,
    }
    kinds = Counter(
        pert["perturbation_type"] for pert in dumped["genotype"]["perturbations"]
    )
    assert kinds["heterologous_pathway"] == 5
    assert kinds["crispr_interference"] >= 1


def test_the_campaign_reference_is_its_cycles_control_over_the_records_own_keys(
    built_campaign: Any, tmp_path: Path
) -> None:
    """The reference is key-matched to the record, and is the cycle's control mean."""
    references = pd.read_csv(
        osp.join(built_campaign.root, "preprocess/cycle_references.csv")
    )
    assert sorted(references["cycle"]) == list(range(c25.EXPECTED_CAMPAIGN_REFERENCES))
    assert set(references["n_proteins"]) == {CAMPAIGN_RESOLVED_ACCESSIONS}
    proteome = c25.read_campaign_proteome(
        str(c25.raw_mirror_dir(str(tmp_path / "data_root")) / c25.DRYAD_TOP3_REL)
    )
    locus_of = {**CAMPAIGN_AGREEING, CAMPAIGN_DISAGREEING: CAMPAIGN_DISAGREEING_GOA}
    controls = [
        index
        for index, culture in enumerate(proteome.cultures)
        if culture.is_control and culture.cycle == 0
    ]
    expected = c25.aggregate_campaign_profile(
        proteome, controls, locus_of, label="dbtl0"
    )
    for index in range(len(built_campaign)):
        record = built_campaign[index]
        experiment = record["experiment"]
        dumped = experiment if isinstance(experiment, dict) else experiment.model_dump()
        reference = record["reference"]
        ref = reference if isinstance(reference, dict) else reference.model_dump()
        keys = set(dumped["phenotype"]["protein_abundance"])
        assert set(ref["phenotype_reference"]["protein_abundance"]) == keys
    blanked = next(
        index
        for index in range(len(built_campaign))
        if CAMPAIGN_AGREEING[CAMPAIGN_BLANKED]
        not in (
            built_campaign[index]["experiment"]["phenotype"]["protein_abundance"]
            if isinstance(built_campaign[index]["experiment"], dict)
            else built_campaign[index]["experiment"].model_dump()["phenotype"][
                "protein_abundance"
            ]
        )
    )
    reference = built_campaign[blanked]["reference"]
    ref = reference if isinstance(reference, dict) else reference.model_dump()
    stored = ref["phenotype_reference"]["protein_abundance"]
    assert CAMPAIGN_AGREEING[CAMPAIGN_BLANKED] not in stored
    for locus, value in stored.items():
        assert value == pytest.approx(expected.abundance[locus])


def test_the_campaign_accounting_names_both_accession_drop_rules(
    built_campaign: Any,
) -> None:
    """No record is dropped; the two accession rules carry their own members."""
    accounting = c25.BuildAccounting.model_validate_json(
        Path(
            osp.join(built_campaign.root, "preprocess/build_accounting.json")
        ).read_text()
    )
    accounting.check()
    assert accounting.source_rows == len(_campaign_cultures())
    assert accounting.candidate_records == _synthetic_campaign_cultures()
    assert accounting.kept_records == _synthetic_campaign_cultures()
    assert accounting.dropped_records == 0
    rules = {rule.rule: rule for rule in accounting.rules}
    assert rules["accession_has_no_locus_tag_in_the_goa_proteome_file"].items == [
        CAMPAIGN_UNMAPPED
    ]
    assert rules["accession_names_several_loci"].items == [CAMPAIGN_MULTI_LOCUS]
    dropped = pd.read_csv(
        osp.join(built_campaign.root, "preprocess/dropped_accessions.csv")
    )
    assert set(dropped["accession"]) == {CAMPAIGN_UNMAPPED, CAMPAIGN_MULTI_LOCUS}
    multi = dropped.loc[dropped["accession"] == CAMPAIGN_MULTI_LOCUS].iloc[0]
    assert multi["detail"] == ";".join(CAMPAIGN_MULTI_LOCI)


def test_the_campaign_build_refuses_a_resolved_fraction_below_its_floor(
    synthetic_mirror: Path,
    synthetic_kt2440: Any,
    campaign_patches: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The floor is a measured property of the deposit, so falling under it refuses."""
    monkeypatch.setattr(
        c25.CampaignProteomeCarruthers2025Dataset, "MIN_RESOLVED_FRACTION", 0.99
    )
    with pytest.raises(LocusTagResolutionError, match="reach one"):
        c25.CampaignProteomeCarruthers2025Dataset(
            root=str(tmp_path / "build" / "floor"), pputida_genome=synthetic_kt2440
        )


def test_the_campaign_build_refuses_two_accessions_that_reach_one_locus(
    synthetic_mirror: Path,
    synthetic_kt2440: Any,
    campaign_patches: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A locus reached by two accessions would key two proteins' abundance to it."""
    collided = _synthetic_crosswalk().model_copy(
        update={
            "single": {
                **CAMPAIGN_AGREEING,
                CAMPAIGN_DISAGREEING: CAMPAIGN_AGREEING["QPP_0368"],
            }
        }
    )
    monkeypatch.setattr(c25, "uniprot_locus_crosswalk", lambda *a, **k: collided)
    with pytest.raises(RuntimeError, match="name one locus from several"):
        c25.CampaignProteomeCarruthers2025Dataset(
            root=str(tmp_path / "build" / "collision"), pputida_genome=synthetic_kt2440
        )


def test_the_campaign_battery_passes_l0_to_l4_on_the_synthetic_build(
    built_campaign: Any,
    synthetic_mirror: Path,
    synthetic_kt2440: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L0 to L4, the titer pairing and the L4 re-derivation from the deposited bytes."""
    monkeypatch.setattr(c25, "bacterial_genome", lambda *a, **k: synthetic_kt2440)
    monkeypatch.setattr(
        c25, "uniprot_locus_crosswalk", lambda *a, **k: _synthetic_crosswalk()
    )
    records = [built_campaign[index] for index in range(len(built_campaign))]
    report = c25.campaign_proteome_report(records, str(synthetic_mirror))
    assert report.passed, [
        (r.level, r.name, r.message) for r in report.results if not r.passed
    ]
    assert report.levels_covered == {Level.L0, Level.L1, Level.L2, Level.L3, Level.L4}


def test_verify_build_refuses_a_family_it_does_not_serve(tmp_path: Path) -> None:
    """The dispatcher names its three families rather than guessing one."""
    with pytest.raises(Exception):
        c25.verify_build(
            str(tmp_path),
            str(tmp_path),
            family="not_a_family",  # type: ignore[arg-type]
        )


CAMPAIGN_PROTEOME_ROOT = osp.join(
    DATA_ROOT, "data/torchcell/campaign_proteome_carruthers2025"
)
requires_built_campaign = pytest.mark.skipif(
    not osp.isdir(osp.join(CAMPAIGN_PROTEOME_ROOT, "processed/lmdb")),
    reason="requires the built Carruthers 2025 campaign proteome LMDB under $DATA_ROOT",
)


@pytest.mark.data
@requires_built_campaign
def test_the_built_campaign_store_pairs_the_titers_and_passes_l0_to_l4() -> None:
    """The released shape: 465 strain-cycles, 7 controls, 1,842 of 2,187 accessions."""
    from torchcell.verification.runners import load_records

    records = load_records(CAMPAIGN_PROTEOME_ROOT)
    assert len(records) == c25.EXPECTED_CAMPAIGN_PROTEOME_RECORDS
    report = c25.campaign_proteome_report(records, DATA_ROOT)
    assert report.passed, [
        (r.level, r.name, r.message) for r in report.results if not r.passed
    ]
    assert report.levels_covered == {Level.L0, Level.L1, Level.L2, Level.L3, Level.L4}


@pytest.mark.data
@requires_built_campaign
def test_the_built_campaign_accounting_drops_accessions_but_never_a_record() -> None:
    """345 of 2,187 accessions carry no single locus; all 465 records are kept."""
    accounting = c25.BuildAccounting.model_validate_json(
        Path(
            osp.join(CAMPAIGN_PROTEOME_ROOT, "preprocess/build_accounting.json")
        ).read_text()
    )
    accounting.check()
    assert accounting.source_rows == 1497
    assert accounting.control_rows == 78 + 12
    assert accounting.kept_records == c25.EXPECTED_CAMPAIGN_PROTEOME_RECORDS
    assert accounting.dropped_records == 0
    dropped = pd.read_csv(
        osp.join(CAMPAIGN_PROTEOME_ROOT, "preprocess/dropped_accessions.csv")
    )
    assert len(dropped) == 345
    assert set(dropped["reason"]) == {
        "accession_names_several_loci",
        "no_locus_tag_in_the_goa_proteome_file",
    }
    references = pd.read_csv(
        osp.join(CAMPAIGN_PROTEOME_ROOT, "preprocess/cycle_references.csv")
    )
    assert sorted(references["cycle"]) == list(range(c25.EXPECTED_CAMPAIGN_REFERENCES))
    assert list(references["control_cultures"]) == [18, 12, 12, 12, 12, 12, 12]
