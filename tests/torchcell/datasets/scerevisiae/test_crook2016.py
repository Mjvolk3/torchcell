# tests/torchcell/datasets/scerevisiae/test_crook2016.py
"""Crook 2016 loader: the Table 1-3 audit, the cassette sequences, the typed doses.

The 11 released rows are a literal in the loader, so the load-bearing tests are the
audits: every cell of every stored row must be a cell of its table in the sha256-pinned
MinerU 4.2.3 OCR of the article, and every Table S11 insert read from the 4.2.3 OCR of
the SI must have exactly the length its row's "Size (bp)" cell states (which is what
proves the cassette-to-row mapping). Both run against the real OCR when the mirror is
mounted, and against synthetic OCR text laid out the way MinerU lays those tables out
(so every pass and refusal path runs without the mirror).
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import os.path as osp
import re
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
    assert {s["sha256"] for s in statements} == {
        c.PAPER_MD_SHA256,
        c.ARTICLE_OCR_SHA256,
    }
    assert statements[2]["source_uri"] == c.ARTICLE_OCR_REL
    assert "75 \\%" in statements[0]["quote"] and "39 \\%" in statements[0]["quote"]
    assert "284 \\%" in statements[1]["quote"]
    assert "347 %" in statements[2]["quote"] and "3100 %" in statements[2]["quote"]
    mirror_md = _mirror(c.PAPER_MD_REL)
    mirror_ocr = _mirror(c.ARTICLE_OCR_REL)
    if mirror_md is None or mirror_ocr is None:
        pytest.skip("raw mirror not mounted")
    text = {
        c.PAPER_MD: Path(mirror_md).read_text(encoding="utf-8"),
        c.ARTICLE_OCR_REL: Path(mirror_ocr).read_text(encoding="utf-8"),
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
    assert c.MEDIUM_SELECTION.value == "YSC-Trp-Leu"
    assert c.MEDIUM_SELECTION.quote == (
        "p415-GPD- p414-GPD-rad9- none BY4741 Δtrp1 YSC-Trp-Dicer-TEF-Ago2 "
        "Hsp70KD1-rad9'-TEF' Leu"
    )
    assert c.MEDIUM_SELECTION.provenance.source_uri == c.SI_OCR_REL
    assert c.MEDIUM_SELECTION.provenance.sha256 == c.SI_OCR_SHA256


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
    with pytest.raises(RuntimeError, match="Table 1 is not present in ocr/"):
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


def test_every_stored_row_is_cell_exact_in_the_pinned_article_ocr() -> None:
    path = _mirror(c.ARTICLE_OCR_REL)
    if path is None:
        pytest.skip("raw mirror not mounted")
    text = Path(path).read_text(encoding="utf-8")
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == c.ARTICLE_OCR_SHA256
    tables = c.read_released_tables(text)
    assert [len(body) for body in tables.values()] == [18, 14, 3]
    assert tables["Table 1"][8] == [
        "SSB1",
        "217/217",
        "1e-109",
        "Ribosome-associated molecular chaperone",
        "256",
        "$pTDH3$",
        "0.089 ± 0.007",
        "16.3",
    ]
    assert c.audit_released_rows(text) == {"Table 1": 18, "Table 2": 14, "Table 3": 3}


def test_every_cassette_insert_has_the_length_its_row_states() -> None:
    path = _mirror(c.SI_OCR_REL)
    if path is None:
        pytest.skip("raw mirror not mounted")
    sequences = c.audit_cassette_sequences(Path(path).read_text(encoding="utf-8"))
    assert len(sequences) == 11
    assert sequences["ADH1KD 3"].startswith("TTTATGATTTTTATTATTAAATAAGTTATA")
    assert len(sequences["ADE5,7K D"]) == 403
    assert len(sequences["VMA1KD"]) == 64


def test_every_sourced_value_is_backed_by_its_verbatim_quote() -> None:
    data_root = os.environ.get("DATA_ROOT")
    if data_root is None or not osp.isdir(osp.join(data_root, "torchcell-library")):
        pytest.skip("torchcell-library mirror not mounted")
    library_root = osp.join(data_root, "torchcell-library")
    values = [value for value in vars(c).values() if isinstance(value, SourcedValue)]
    assert len(values) >= 10
    assert {value.provenance.source_uri for value in values} == {
        c.PAPER_MD,
        c.SI_OCR_REL,
    }
    for value in values:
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


# --------------------------------------------------------------------------- #
# Synthetic OCR: Tables 1-3 and Table S11 laid out the way MinerU 4.2.3 lays them out
# --------------------------------------------------------------------------- #
_HEADER = (
    "<tr><td>Target name</td><td>Maps to</td><td>Match length (bp)</td><td>e value</td>"
    "<td>Function or closest annotation on genome</td><td>Size (bp)</td>"
    "<td>Promoter</td><td>Growth rate ( $h^{-1}$ )</td><td>% Improvement</td></tr>"
)


def _spelled(table: str, literal: str) -> str:
    return c.OCR_CELL_SPELLINGS.get((table, literal), literal)


def _tr(cells: list[str], rowspan: int | None = None) -> str:
    first = f'<td rowspan="{rowspan}">' if rowspan else "<td>"
    tds = [
        f"{first if i == 0 else '<td>'}{html.escape(cell)}</td>"
        for i, cell in enumerate(cells)
    ]
    return "<tr>" + "".join(tds) + "</tr>"


def _table_rows(table: str) -> list[str]:
    """One ``<tr>`` per printed target, laid out as MinerU lays out the table.

    A regrouped target opens the NEXT label's span, pushing that label's values one
    row down, as MinerU does for Hsp70 KD (2).
    """
    out: list[str] = []
    carried: list[str] | None = None
    for row in [r for r in c.RELEASED_ROWS if r.table == table]:
        values = [
            _spelled(table, str(row.size_bp)),
            _spelled(table, row.promoter),
            f"{row.growth_rate} ± {row.uncertainty}",
            str(row.percent_improvement),
        ]
        own: list[list[str]] = []
        moved: list[list[str]] = []
        for target in row.targets:
            cells = [
                _spelled(table, target.maps_to),
                _spelled(table, target.match_length),
                _spelled(table, target.e_value),
                _spelled(table, target.annotation),
            ]
            key = (row.target_name, target.maps_to, target.match_length)
            (moved if key in c.OCR_REGROUPED_TARGETS else own).append(cells)
        blank = ["", "", "", ""]
        if carried is None:
            out.append(_tr([row.target_name, *own[0], *values], len(own)))
            out.extend(_tr([*cells, *blank]) for cells in own[1:])
        else:
            out.append(_tr([row.target_name, *carried, *blank], len(own) + 1))
            out.append(_tr([*own[0], *values]))
            out.extend(_tr([*cells, *blank]) for cells in own[1:])
        carried = moved[0] if moved else None
    return out


def _article_text() -> str:
    parts = ["# Identification of gene knockdown targets\n"]
    for table in c.RELEASED_TABLES:
        rows = "".join(_table_rows(table))
        parts.append(
            f"\n{table} hits (BLAST, e value cutoff = 1e-5)\n\n"
            f"<table>{_HEADER}{rows}</table>\n"
        )
    return "".join(parts)


def test_the_synthetic_tables_carry_the_ocr_layout() -> None:
    tables = c.read_released_tables(_article_text())
    assert [len(body) for body in tables.values()] == [18, 14, 3]
    assert tables["Table 1"][7] == [
        "Hsp70 KD (2)",
        "ECM10",
        "69/95",
        "4e-8",
        "Plays a role in mitochondrial protein translocation",
        "",
        "",
        "",
        "",
    ]
    assert tables["Table 2"][1][1:5] == [
        "ChrIV:555646-555779",
        "133/134",
        "3e-63",
        "CDS and 3'UTR of triose phosphate isomerase TPI1",
    ]
    assert tables["Table 3"][0][6] == "$pTDH3$"


def test_the_row_audit_passes_every_row_in_the_ocr_layout() -> None:
    assert c.audit_released_rows(_article_text()) == {
        "Table 1": 18,
        "Table 2": 14,
        "Table 3": 3,
    }


def test_the_row_audit_names_a_missing_improvement_cell() -> None:
    text = _article_text().replace("<td>16.3</td>", "<td></td>")
    expected = (
        "Hsp70 KD (2): values ['256', '$pTDH3$', '0.089 ± 0.007', '16.3'], OCR has "
        "[['256', '$pTDH3$', '0.089 ± 0.007', '']]"
    )
    with pytest.raises(RuntimeError, match=re.escape(expected)):
        c.audit_released_rows(text)


def test_the_row_audit_refuses_a_spelling_not_listed() -> None:
    text = _article_text().replace("ChrIV:130188–130238", "ChrIV:130188-130238")
    with pytest.raises(RuntimeError) as err:
        c.audit_released_rows(text)
    assert str(err.value) == (
        f"2 released-row cells disagree with {c.ARTICLE_OCR_REL}: ["
        "\"VMA1 KD: target ['ChrIV:130188–130238', '50/51', '3e-18', '110 bp "
        "downstream of VMA1'] not in its rows\", 'Table 3: OCR rows claimed [1, 2]']"
    )


def test_the_row_audit_refuses_an_ocr_row_no_target_claims() -> None:
    extra = _tr(["ENO3", "1/2", "1e-5", "Enolase III", "", "", "", ""])
    text = _article_text().replace("</table>\n", f"{extra}</table>\n")
    with pytest.raises(
        RuntimeError, match=re.escape("Table 3: OCR rows claimed [0, 1, 2]")
    ):
        c.audit_released_rows(text)


def test_the_row_audit_refuses_a_relabelled_row() -> None:
    text = _article_text().replace(">ENO1/2 KD<", ">ENO1 KD<")
    with pytest.raises(
        RuntimeError,
        match=re.escape("Table 3: OCR target names ['VMA1 KD', 'ENO1 KD']"),
    ):
        c.audit_released_rows(text)


def test_the_row_audit_refuses_a_row_of_the_wrong_width() -> None:
    text = _article_text().replace(
        "<td>Enolase I, a phosphopyruvate hydratase</td>", ""
    )
    with pytest.raises(RuntimeError, match="Table 3 has an OCR row of 7 cells"):
        c.audit_released_rows(text)


def test_the_row_audit_refuses_a_missing_table() -> None:
    text = _article_text().replace("\nTable 3 ", "\nTabel 3 ")
    with pytest.raises(
        RuntimeError, match=f"Table 3 is not present in {c.ARTICLE_OCR_REL}"
    ):
        c.audit_released_rows(text)


def test_the_row_audit_refuses_a_stale_spelling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(c.OCR_CELL_SPELLINGS, ("Table 3", "ENO9"), "ENO-9")
    with pytest.raises(
        RuntimeError,
        match=re.escape(
            "OCR_CELL_SPELLINGS entries no row uses: [('Table 3', 'ENO9')]"
        ),
    ):
        c.audit_released_rows(_article_text())


def test_the_regrouped_hit_is_accepted_only_where_it_is_listed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = _article_text()
    monkeypatch.setattr(c, "OCR_REGROUPED_TARGETS", frozenset())
    with pytest.raises(RuntimeError) as err:
        c.audit_released_rows(text)
    assert str(err.value) == (
        f'2 released-row cells disagree with {c.ARTICLE_OCR_REL}: ["Hsp70 KD (1): '
        "target ['ECM10', '69/95', '4e-8', 'Plays a role in mitochondrial protein "
        "translocation'] not in its rows\", 'Table 1: OCR rows claimed [0, 1, 2, 3, 4, "
        "5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]']"
    )


def _sequences() -> dict[str, str]:
    """A distinct insert of exactly each row's 'Size (bp)', keyed by its SI name."""
    bases = "ACGTTGCAAC" * 50
    return {
        row.sequence_name: ("N" + bases[index:])[: row.size_bp]
        for index, row in enumerate(c.RELEASED_ROWS)
    }


def _cassette(name: str, sequence: str) -> tuple[str, str]:
    head, *tail = name.split(" ")
    chunks = [sequence[i : i + 50] for i in range(0, len(sequence), 50)]
    return " ".join([chunks[0], *tail, *chunks[1:]]), head


def _si_text(sequences: dict[str, str]) -> str:
    lines = [
        "Table S11. Knockdown cassettes reported in this study",
        "",
        "| Name Sequence |",
        "| --- |",
    ]
    for name in c.SEQUENCE_NAMES[:-1]:
        body, head = _cassette(name, sequences[name])
        lines.append(f"| {head} {body} |")
    body, head = _cassette(c.SEQUENCE_NAMES[-1], sequences[c.SEQUENCE_NAMES[-1]])
    lines += ["", f"**{head}**{body}", "", "## References", "", "Crook NC (2011) TACT"]
    return "\n".join(lines)


def test_the_sequence_reader_takes_each_insert_apart_from_its_interleaved_name() -> (
    None
):
    sequences = _sequences()
    text = _si_text(sequences)
    first_line = sequences["Hsp70KD 1"][:50]
    assert f"| Hsp70KD {first_line} 1 {sequences['Hsp70KD 1'][50:100]} " in text
    assert f"**ENO1/2K**{sequences['ENO1/2K D'][:50]} D " in text
    read = c.read_cassette_sequences(text)
    assert read == sequences
    assert read["ENO1/2K D"][:12] == "NACGTTGCAACA"
    assert {name: len(seq) for name, seq in read.items()}["ADE5,7K D"] == 403
    assert c.audit_cassette_sequences(text) == sequences


def test_the_sequence_reader_refuses_another_interleaved_token() -> None:
    text = _si_text(_sequences()).replace(" D ", " X ", 1)
    with pytest.raises(
        RuntimeError, match=re.escape("Table S11 ADE5,7K D: interleaved token ['X']")
    ):
        c.read_cassette_sequences(text)


def test_the_sequence_reader_refuses_a_non_nucleotide_token() -> None:
    sequences = _sequences()
    text = _si_text(sequences).replace("| VMA1KD ", "| VMA1KD ACGU ", 1)
    with pytest.raises(RuntimeError, match="Table S11 VMA1KD: a non-nucleotide token"):
        c.read_cassette_sequences(text)


def test_the_sequence_reader_refuses_a_missing_cassette() -> None:
    text = _si_text(_sequences()).replace("| VMA1KD ", "| VMA1 ", 1)
    with pytest.raises(
        RuntimeError, match="Table S11 does not name VMA1KD after offset"
    ):
        c.read_cassette_sequences(text)


def test_the_length_audit_names_an_insert_one_base_short() -> None:
    sequences = _sequences()
    sequences["ADHKD1"] = sequences["ADHKD1"][:-1]
    with pytest.raises(RuntimeError) as err:
        c.audit_cassette_sequences(_si_text(sequences))
    assert str(err.value) == (
        "Table S11 insert lengths disagree with the 'Size (bp)' column: "
        "[('ADH KD (1)', 212, 211)]"
    )


# --------------------------------------------------------------------------- #
# Raw mirror deposit of the versioned OCR
# --------------------------------------------------------------------------- #
_BLOBS = {
    "PDF_SHA256": b"article pdf bytes",
    "PAPER_MD_SHA256": b"first ocr markdown",
    "ESM_SHA256": b"springer esm bytes",
    "ARTICLE_OCR_SHA256": b"mineru 4.2.3 article markdown",
    "SI_OCR_SHA256": b"mineru 4.2.3 si markdown",
}


def _digest(pin: str) -> str:
    return hashlib.sha256(_BLOBS[pin]).hexdigest()


def _processing(input_pin: str) -> dict[str, object]:
    return {
        "processor": "torchcell.literature.ocr.ocr_pdfs_into",
        "tool": "mineru",
        "version": "4.2.3",
        "params": {"tier": "standard", "dpi": 200},
        "input_sha256": [_digest(input_pin)],
    }


def _ledger(**overrides: str) -> dict[str, object]:
    entries = [
        ("paper.pdf", "PDF_SHA256", c.ARTICLE_OCR_REL, "ARTICLE_OCR_SHA256"),
        ("si/si1.pdf", "ESM_SHA256", c.SI_OCR_REL, "SI_OCR_SHA256"),
    ]
    ledger: dict[str, object] = {
        "citation_key": c.CITATION_KEY,
        "variant": c.OCR_VARIANT,
        "entries": [
            {
                "pdf": pdf,
                "pdf_sha256": _digest(pdf_pin),
                "markdown": markdown,
                "markdown_sha256": overrides.get(markdown, _digest(md_pin)),
                "mineru_version": "4.2.3",
                "tier": "standard",
                "processing": _processing(pdf_pin),
                "ocr_at": "2026-12-01T17:13:29.442120+00:00",
            }
            for pdf, pdf_pin, markdown, md_pin in entries
        ],
    }
    return ledger


def _stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ledger: dict[str, object]
) -> tuple[Path, str]:
    """A literature key directory with its ledger, and a raw mirror holding the ESM."""
    for pin in _BLOBS:
        monkeypatch.setattr(c, pin, _digest(pin))
    library = tmp_path / "torchcell-library" / c.CITATION_KEY
    staged: list[tuple[str, bytes]] = [
        ("paper.pdf", _BLOBS["PDF_SHA256"]),
        ("paper.md", _BLOBS["PAPER_MD_SHA256"]),
        (c.ARTICLE_OCR_REL, _BLOBS["ARTICLE_OCR_SHA256"]),
        (c.SI_OCR_REL, _BLOBS["SI_OCR_SHA256"]),
        (c.OCR_LEDGER_REL, json.dumps(ledger).encode()),
    ]
    for relpath, blob in staged:
        (library / relpath).parent.mkdir(parents=True, exist_ok=True)
        (library / relpath).write_bytes(blob)
    data_root = str(tmp_path / "dr")
    esm = c.raw_mirror_dir(data_root) / c.ESM_REL
    esm.parent.mkdir(parents=True)
    esm.write_bytes(_BLOBS["ESM_SHA256"])
    return library, data_root


def _deposit(library: Path, data_root: str) -> Path:
    return c.deposit_raw_mirror(
        pdf_path=library / "paper.pdf",
        paper_md_path=library / "paper.md",
        ocr_ledger_path=library / c.OCR_LEDGER_REL,
        data_root=data_root,
    )


def test_the_deposit_adds_both_ocr_files_with_their_ledger_processing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library, data_root = _stage(tmp_path, monkeypatch, _ledger())
    root = _deposit(library, data_root)
    assert root == c.raw_mirror_dir(data_root)
    manifest = c.load_manifest(data_root)
    assert [(f.path, f.role, f.sha256) for f in manifest.files] == [
        ("paper.pdf", "paper_pdf", _digest("PDF_SHA256")),
        ("paper.md", "paper_ocr", _digest("PAPER_MD_SHA256")),
        ("si/ESM1.pdf", "si_pdf", _digest("ESM_SHA256")),
        (
            "ocr/mineru-4.2.3-standard/paper.md",
            "paper_ocr",
            _digest("ARTICLE_OCR_SHA256"),
        ),
        ("ocr/mineru-4.2.3-standard/si/si1.md", "si_ocr", _digest("SI_OCR_SHA256")),
    ]
    by_path = {record.path: record for record in manifest.files}
    processing = by_path[c.SI_OCR_REL].processing
    assert processing is not None
    assert processing.model_dump() == _processing("ESM_SHA256")
    assert by_path[c.SI_OCR_REL].bytes == len(_BLOBS["SI_OCR_SHA256"])
    assert (root / c.ARTICLE_OCR_REL).read_bytes() == _BLOBS["ARTICLE_OCR_SHA256"]
    assert c.manifest_sha256(manifest, c.ARTICLE_OCR_REL) == _digest(
        "ARTICLE_OCR_SHA256"
    )
    _deposit(library, data_root)
    assert [f.path for f in c.load_manifest(data_root).files] == [
        f.path for f in manifest.files
    ]


def test_the_deposit_refuses_a_ledger_off_the_pins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = _ledger(**{c.SI_OCR_REL: "0" * 64})
    library, data_root = _stage(tmp_path, monkeypatch, ledger)
    with pytest.raises(RuntimeError) as err:
        _deposit(library, data_root)
    assert str(err.value) == (
        f"ledger records {_digest('ESM_SHA256')} -> {'0' * 64} for {c.SI_OCR_REL}, "
        f"not the pinned {_digest('ESM_SHA256')} -> {_digest('SI_OCR_SHA256')}"
    )
    assert not (c.raw_mirror_dir(data_root) / c.SI_OCR_REL).exists()


def test_the_deposit_refuses_a_present_file_with_other_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library, data_root = _stage(tmp_path, monkeypatch, _ledger())
    dest = c.raw_mirror_dir(data_root) / c.ARTICLE_OCR_REL
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"another ocr")
    with pytest.raises(RuntimeError, match="exists with a different sha256; refusing"):
        _deposit(library, data_root)


def test_the_deposit_refuses_a_missing_or_changed_esm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library, data_root = _stage(tmp_path, monkeypatch, _ledger())
    esm = c.raw_mirror_dir(data_root) / c.ESM_REL
    esm.write_bytes(b"changed")
    with pytest.raises(
        RuntimeError, match="is present with a different sha256; refusing"
    ):
        _deposit(library, data_root)
    esm.unlink()
    with pytest.raises(
        RuntimeError, match="the Springer ESM is missing from the mirror"
    ):
        _deposit(library, data_root)


def test_a_ledger_entry_is_read_only_from_this_key_and_variant() -> None:
    ledger = c.VersionedOcrLedger.model_validate(_ledger())
    entry = c.ocr_ledger_entry(ledger, c.SI_OCR_REL)
    assert (entry.pdf, entry.mineru_version, entry.tier) == (
        "si/si1.pdf",
        "4.2.3",
        "standard",
    )
    with pytest.raises(RuntimeError, match="ledger has 0 entries for paper.md"):
        c.ocr_ledger_entry(ledger, "paper.md")
    other = ledger.model_copy(update={"variant": "mineru-2.7.6"})
    with pytest.raises(
        RuntimeError,
        match=re.escape(
            f"ledger is {c.CITATION_KEY}/mineru-2.7.6, not {c.CITATION_KEY}/{c.OCR_VARIANT}"
        ),
    ):
        c.ocr_ledger_entry(other, c.SI_OCR_REL)
