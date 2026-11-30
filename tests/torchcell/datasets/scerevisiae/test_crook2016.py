# tests/torchcell/datasets/scerevisiae/test_crook2016.py
"""Crook 2016 loader: the Table 1-3 audit, the cassette sequences, the typed doses.

The 11 released rows are a literal in the loader, so the load-bearing tests are the
audits: every stored row must appear VERBATIM in the sha256-pinned article PDF's text
layer, and every Table S11 insert must have exactly the length its row's "Size (bp)"
cell states (which is what proves the cassette-to-row mapping). Those two skip when the
mirror is not mounted; everything else is pure.
"""

from __future__ import annotations

import os
import os.path as osp
from pathlib import Path

import pytest

from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.media import SC
from torchcell.datamodels.schema import (
    AssayType,
    ConcentrationUnit,
    DoseBasis,
    GeneAdditionPerturbation,
    Localization,
    MeasurementType,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SampleUnit,
    SmallMoleculePerturbation,
    UncertaintyType,
)
from torchcell.datasets.scerevisiae import crook2016 as c
from torchcell.verification.sourced import SourcedValue, audit_sourced_value

# --------------------------------------------------------------------------- #
# Counts
# --------------------------------------------------------------------------- #


def test_the_release_is_eleven_rows_over_three_tables() -> None:
    assert (len(c.TABLE_1_ROWS), len(c.TABLE_2_ROWS), len(c.TABLE_3_ROWS)) == (2, 7, 2)
    assert len(c.RELEASED_ROWS) == 11
    assert len({row.target_name for row in c.RELEASED_ROWS}) == 11
    assert sorted(row.sequence_name for row in c.RELEASED_ROWS) == sorted(
        c.SEQUENCE_NAMES
    )


def test_every_row_keeps_its_released_target_map() -> None:
    by_name = {row.target_name: row for row in c.RELEASED_ROWS}
    assert [len(row.targets) for row in c.RELEASED_ROWS] == [
        8,
        10,
        1,
        1,
        4,
        2,
        4,
        1,
        1,
        1,
        2,
    ]
    assert [t.maps_to for t in by_name["Hsp70 KD (1)"].targets] == [
        "SSB1",
        "SSB2",
        "SSA2",
        "SSA1",
        "SSC1",
        "KAR2",
        "SSA3",
        "ECM10",
    ]
    assert [t.maps_to for t in by_name["Hsp70 KD (2)"].targets][-1] == "SSQ1"
    ty1 = by_name["Ty1 gag-pol KD"].targets[0]
    assert (ty1.maps_to, ty1.match_length, ty1.e_value) == (
        "Ty1 gag-pol (40 matches)",
        "(231/231)-(50/51)",
        "4e-114 to 2e-16",
    )


# --------------------------------------------------------------------------- #
# Named rows, exact values
# --------------------------------------------------------------------------- #


def test_hsp70_kd_1_row_carries_table_1s_exact_numbers() -> None:
    row = c.TABLE_1_ROWS[0]
    assert (row.target_name, row.promoter, row.size_bp) == (
        "Hsp70 KD (1)",
        "pTDH3",
        104,
    )
    assert (row.growth_rate, row.uncertainty, row.percent_improvement) == (
        0.103,
        0.008,
        33.8,
    )
    first = row.targets[0]
    assert (first.match_length, first.e_value) == ("96/96", "5e-44")
    assert first.annotation == "Ribosome-associated molecular chaperone"


def test_adh_kd_1_and_eno_rows_carry_their_exact_numbers() -> None:
    by_name = {row.target_name: row for row in c.RELEASED_ROWS}
    adh1 = by_name["ADH KD (1)"]
    assert (adh1.growth_rate, adh1.uncertainty, adh1.percent_improvement) == (
        0.063,
        0.001,
        68.8,
    )
    assert adh1.size_bp == 212 and adh1.promoter == "pTDH3"
    eno = by_name["ENO1/2 KD"]
    assert (eno.growth_rate, eno.uncertainty, eno.percent_improvement) == (
        0.081,
        0.017,
        28.6,
    )
    assert eno.table == "Table 3" and eno.size_bp == 163
    assert c.PARENT_ROW.target_name == "ADH1 KD (3)"


# --------------------------------------------------------------------------- #
# Genotype
# --------------------------------------------------------------------------- #


def test_a_first_round_genotype_is_host_machinery_cassette_and_its_targets() -> None:
    row = c.TABLE_1_ROWS[0]
    genotype = c.genotype_for(row)
    assert len(genotype.perturbations) == 2 + 1 + 1 + 8
    additions = [
        p for p in genotype.perturbations if isinstance(p, GeneAdditionPerturbation)
    ]
    assert {p.systematic_gene_name for p in additions} == {
        "Dicer",
        "Ago2",
        "Hsp70 KD (1)",
    }
    cassette = next(p for p in additions if p.systematic_gene_name == "Hsp70 KD (1)")
    assert cassette.localization is Localization.episomal_replicon
    assert cassette.integration_locus is None
    assert cassette.is_heterologous is False
    assert cassette.placement is None
    assert cassette.gapped_fields() == {"placement"}
    released = [
        p
        for p in genotype.perturbations
        if isinstance(p, ReleasedIdentifierPerturbation)
    ]
    targets = [p for p in released if p.released_kind is ReleasedKind.rnai_knockdown]
    assert len(targets) == 8
    assert {p.strain_label for p in targets} == {"Hsp70 KD (1)"}
    assert targets[0].mechanism_so == ("SO:0000337", "RNAi_reagent")
    assert targets[0].crispr is None
    assert {p.strain_id for p in targets} == {"BY4741 Δtrp1"}
    assert cassette.source_organism == "Saccharomyces cerevisiae"
    assert cassette.replicon_statement == "centromeric plasmid"
    trp1 = next(p for p in released if p.released_kind is ReleasedKind.deletion)
    assert (trp1.systematic_gene_name, trp1.cassette) == ("trp1", "KanMX")
    assert trp1.strain_id == "BY4741 Δtrp1" == c.HOST_FIRST_ROUND.value


def test_a_second_round_genotype_carries_the_integrated_adh1_kd_3_parent() -> None:
    row = next(r for r in c.TABLE_3_ROWS if r.target_name == "ENO1/2 KD")
    genotype = c.genotype_for(row)
    additions = {
        p.systematic_gene_name: p
        for p in genotype.perturbations
        if isinstance(p, GeneAdditionPerturbation)
    }
    assert set(additions) == {"Dicer", "Ago2", "ADH1 KD (3)", "ENO1/2 KD"}
    parent = additions["ADH1 KD (3)"]
    assert parent.localization is Localization.chromosomal_integration
    assert parent.integration_locus == "TRP1"
    released = [
        p
        for p in genotype.perturbations
        if isinstance(p, ReleasedIdentifierPerturbation)
    ]
    assert {p.released_kind for p in released} == {ReleasedKind.rnai_knockdown}
    assert {p.strain_label for p in released} == {"ADH1 KD (3)", "ENO1/2 KD"}
    assert {p.systematic_gene_name for p in released} == {
        "ChrXV:159449–159532",
        "ENO2",
        "ENO1",
    }
    assert not [p for p in released if p.released_kind is ReleasedKind.deletion]
    assert {p.strain_id for p in released} == {"BY4741 trp1::adhkd3"}
    assert c.HOST_SECOND_ROUND.value == "BY4741 trp1::adhkd3"
    assert parent.replicon_statement is None


def test_the_rnai_machinery_is_the_same_constant_background_everywhere() -> None:
    machinery = c.rnai_machinery()
    assert [p.systematic_gene_name for p in machinery] == ["Dicer", "Ago2"]
    for perturbation in machinery:
        assert perturbation.is_heterologous
        assert perturbation.source_organism == "Saccharomyces castellii"
        assert perturbation.construct_name == "p415-GPD-Dicer-TEF-Ago2"
        assert perturbation.localization is Localization.episomal_replicon
        assert perturbation.replicon_statement == "centromeric plasmid"
    assert "Dicer and Argonaute from S. castelli" in c.MACHINERY_ORGANISM.quote
    assert "on a centromeric plasmid" in c.MACHINERY_REPLICON.quote


def test_the_figure_percentages_are_listed_verbatim_and_not_stored() -> None:
    """The four Results percentages read off Figs S4, 6d and 7b, each with its pin."""
    statements = c.FIGURE_RELATIVE_STATEMENTS
    assert [s["figure"] for s in statements] == [
        "Fig. S4A and S4B",
        "Fig. 6d",
        "Fig. 7b",
    ]
    assert {s["sha256"] for s in statements} == {c.PAPER_MD_SHA256, c.PDF_SHA256}
    assert "75 \\%" in statements[0]["quote"] and "39 \\%" in statements[0]["quote"]
    assert "284 \\%" in statements[1]["quote"]
    assert "347 %" in statements[2]["quote"] and "3100 %" in statements[2]["quote"]
    mirror_md = _mirror(c.PAPER_MD_REL)
    mirror_pdf = _mirror(c.PDF_REL)
    if mirror_md is None or mirror_pdf is None:
        pytest.skip("raw mirror not mounted")
    text = {
        c.PAPER_MD: open(mirror_md).read(),
        c.PDF_FILENAME: c.normalized_pdf_text(mirror_pdf),
    }
    for statement in statements:
        assert statement["quote"] in text[statement["source_uri"]], statement["figure"]


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #


def test_the_medium_is_sc_minus_tryptophan_and_leucine() -> None:
    dropped = {component.name for component in c.CROOK_YSC_TRP_LEU.dropouts}
    assert dropped == {"L-tryptophan", "L-leucine"}
    present = {component.compound.name for component in c.CROOK_YSC_TRP_LEU.components}
    assert "L-tryptophan" not in present and "L-leucine" not in present
    assert "D-glucose" in present
    assert len(c.CROOK_YSC_TRP_LEU.components) == len(SC.components) - 2
    assert "YSC-Trp- Leu" in c.MEDIUM_SELECTION.quote


def test_the_butanol_environments_carry_the_sourced_dose() -> None:
    for table, dose in (("Table 2", 9.0), ("Table 3", 10.0)):
        environment = c.environment_for(table)
        (perturbation,) = environment.perturbations
        assert isinstance(perturbation, SmallMoleculePerturbation)
        assert perturbation.compound.inchikey == "LRHPLDYGYMQRHN-UHFFFAOYSA-N"
        assert perturbation.concentration.value == dose
        assert perturbation.concentration.unit is ConcentrationUnit.g_per_l
        assert environment.temperature is not None
        assert environment.temperature.value == 30.0
        assert environment.aerobicity is None
        assert environment.gapped_fields() == {"aerobicity"}


def test_table_1s_isobutanol_dose_is_a_fixed_basis_with_no_value() -> None:
    environment = c.environment_for("Table 1")
    (perturbation,) = environment.perturbations
    assert isinstance(perturbation, SmallMoleculePerturbation)
    assert perturbation.compound.name == "isobutanol"
    assert perturbation.compound.inchikey == "ZXEKIIBDNHEJCQ-UHFFFAOYSA-N"
    assert perturbation.concentration.value is None
    assert perturbation.concentration.unit is None
    assert perturbation.concentration.basis is DoseBasis.fixed
    statement = c.ISOBUTANOL_DOSE_STATEMENT
    assert statement["basis"] == DoseBasis.fixed.value
    assert statement["reason"] == "not_reported_by_primary"
    assert "33.8" in statement["note"] and "11 g/L" in statement["note"]


def test_one_butanol_resolves_to_butan_1_ol() -> None:
    compound = resolved_compound("1-butanol")
    assert compound.inchikey == "LRHPLDYGYMQRHN-UHFFFAOYSA-N"
    assert compound.pubchem_cid == 263
    assert compound.provenance_gaps == []


# --------------------------------------------------------------------------- #
# Phenotype and reference
# --------------------------------------------------------------------------- #


def test_the_uncertainty_is_read_conservatively_with_three_replicates() -> None:
    assert c.UNCERTAINTY_KIND.value == UncertaintyType.standard_error.value
    assert "standard error of the mean among three biological replicates" in (
        c.UNCERTAINTY_KIND.quote
    )
    assert c.N_REPLICATES.value == 3


def test_the_reference_has_no_released_growth_rate() -> None:
    dataset = c.RnaiToleranceCrook2016Dataset.__new__(c.RnaiToleranceCrook2016Dataset)
    dataset.name = "rnai_tolerance_crook2016"
    environment = c.environment_for("Table 2")
    reference = c.RnaiToleranceCrook2016Dataset._reference(
        dataset, environment, "Table 2"
    )
    phenotype = reference.phenotype_reference
    assert phenotype.measurement_type is MeasurementType.growth_rate
    assert phenotype.assay_type is AssayType.liquid_od_growth
    assert phenotype.environment_response is None
    assert phenotype.gapped_fields() == {"environment_response"}
    assert phenotype.n_samples == 3
    assert phenotype.sample_unit is SampleUnit.biological_replicate
    assert phenotype.screen_id == "Table 2"
    assert reference.genome_reference.strain == "BY4741"


# --------------------------------------------------------------------------- #
# Audits
# --------------------------------------------------------------------------- #


def test_the_row_audit_rejects_text_that_does_not_carry_a_row() -> None:
    with pytest.raises(RuntimeError, match="not present verbatim"):
        c.audit_released_rows("nothing like the tables")


def test_the_sequence_reader_refuses_text_without_table_s11() -> None:
    with pytest.raises(RuntimeError, match="Table S11"):
        c.read_cassette_sequences("no supplementary table here")


def _mirror(relpath: str) -> str | None:
    data_root = os.environ.get("DATA_ROOT")
    if data_root is None:
        return None
    path = osp.join(data_root, c.RAW_DIR_REL, relpath)
    return path if osp.exists(path) else None


def test_every_stored_row_is_verbatim_in_the_pinned_article_pdf() -> (
    None
):  # test-quality: allow audit raises on violation
    path = _mirror(c.PDF_REL)
    if path is None:
        pytest.skip("raw mirror not mounted")
    c.audit_released_rows(c.normalized_pdf_text(path))


def test_every_cassette_insert_has_the_length_its_row_states() -> None:
    path = _mirror(c.ESM_REL)
    if path is None:
        pytest.skip("raw mirror not mounted")
    sequences = c.audit_cassette_sequences(c.normalized_pdf_text(path))
    assert len(sequences) == 11
    assert sequences["ADH1KD 3"].startswith("TTTATGATTTTTATTATTAAATAAGTTATA")
    assert len(sequences["ADE5,7K D"]) == 403
    assert len(sequences["VMA1KD"]) == 64


def test_every_sourced_value_is_backed_by_its_verbatim_quote() -> None:
    data_root = os.environ.get("DATA_ROOT")
    if data_root is None or not osp.isdir(osp.join(data_root, "torchcell-library")):
        pytest.skip("torchcell-library mirror not mounted")
    library_root = osp.join(data_root, "torchcell-library")
    si_path = _mirror(c.ESM_REL)
    if si_path is None:
        pytest.skip("raw mirror not mounted")
    si_text = c.normalized_pdf_text(si_path)
    values = [value for value in vars(c).values() if isinstance(value, SourcedValue)]
    assert len(values) >= 10
    for value in values:
        if value.provenance.source_uri == c.ESM_REL:
            assert value.quote in si_text, f"{value.value!r}: SI quote not found"
            continue
        result = audit_sourced_value(value, library_root)
        assert result.passed, f"{value.value!r}: {result.message}"


def test_verify_build_reads_the_registered_environment_response_entry(
    tmp_path: Path,
) -> None:
    """The registry entry is the one spec, and a root that is not its store is refused."""
    from torchcell.verification import runners

    spec = runners.ENVIRONMENT_RESPONSE_DATASETS[c.DATASET_SLUG]
    assert spec["root"] == f"data/torchcell/{c.DATASET_SLUG}"
    assert spec["expected_count"] == len(c.RELEASED_ROWS) == 11
    assert spec["reference_centered"] is False
    assert spec["expected_gapped_reference"] == 11
    assert spec["provenance"].citation_key == c.CITATION_KEY
    assert spec["provenance"].sha256 == c.PDF_SHA256
    with pytest.raises(ValueError, match="is not the registered store"):
        c.verify_build(str(tmp_path / "elsewhere"), data_root=str(tmp_path))
