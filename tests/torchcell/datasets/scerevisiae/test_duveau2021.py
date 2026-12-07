# tests/torchcell/datasets/scerevisiae/test_duveau2021.py
# [[tests.torchcell.datasets.scerevisiae.test_duveau2021]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_duveau2021.py
"""Duveau 2021 loaders: single-site mutants (Supplementary File 6), EMS mutants
(Supplementary File 2) and the EMS mutants re-measured in Supplementary File 6.

Each workbook is written synthetically with openpyxl under the release's ``.xls`` name
into ``<root>/raw/`` so PyG never calls ``download()`` and ``process()`` runs for real.
Every fixture row is a row of the release, copied cell for cell. The two ``slow`` tests
build from the pinned mirror and assert the full released counts (three ``slow``
tests, one per store).
"""

from __future__ import annotations

import hashlib
import json
import os
import os.path as osp
from pathlib import Path
from typing import Any

import openpyxl
import pytest

from torchcell.data import ManifestPinMismatchError
from torchcell.datamodels.schema import VariantType
from torchcell.datasets.scerevisiae import duveau2021 as m
from torchcell.verification.sourced import SourcedValue, audit_sourced_value

_SS_ROWS: list[list[Any]] = [
    [
        *["BSA-Seq", 4, 1007833, "G", "A", 0.758064516, 0.07377049199999997],
        *[-132.2000082, 1.35e-30, 1, "Non synonymous", "YDR270W", "CCC2", 3015],
        *[1005, 720, "GGG", "GAG", "Gly", "Glu", "YPW3190", "CRISPR 1"],
        *[0.9957608435, 0.9349881645, 1.043167642, 0.00708449869678036, 4],
        *[0.00016599152804778, "YPW2140", "Metzger et al. 2016", "Random"],
        *[0.774831203, 1.047634384, 0.00421175936105496, 3, 0.1601569615],
        0.00902406082737232,
    ],
    [
        *["Sanger", 7, 614605, "C", "T", "NA", "NA", "NA", "NA", 0],
        *["Non synonymous", "YGR061C", "ADE6", 4077, 1359, 454, "GGT", "GAT"],
        *["Gly", "Asp", "YPW2916", "Perfetto delitto", 1.01153631333333],
        *[1.45950274783333, 0.390294068833333, 0.0197461396718084, 6],
        *[0.00016599152804778, "YPW2038", "Metzger et al. 2016", "Random"],
        *[1.434028255, 0.386048311, 0.0157617123403372, 3, 0.0254744928333299],
        0.244631050383604,
    ],
]

#: Supplementary File 6 rows whose EMS strain is in ``_EMS_ROWS``: YPW1480, YPW54 on
#: two rows with one reading, and YPW2100, whose File 2 list is one MULTIGENIC row.
_RETEST_ROWS: list[list[Any]] = [
    [
        *["BSA-Seq", 7, 414537, "C", "T", 0.718918919, 0.34337349399999995],
        *[-50.07783564, 1.48e-12, 1, "Non sense", "YGL045W", "RIM8;PAL3", 1629, 543],
        *[146, "CGA", "TGA", "Arg", "Stop", "YPW3088", "Perfetto delitto"],
        *[0.998964934, 0.960833946, 1.047076048, 0.00262525102236897, 3],
        *[0.00016599152804778, "YPW1480", "Metzger et al. 2016", "Random"],
        *[0.965819814, 1.071587816, 0.00454711239295578, 3, 0.004985868],
        0.500077128753599,
    ],
    [
        *["BSA-Seq", 5, 506668, "G", "A", 0.11428571399999998, 0.55, 41.696],
        *[1.07e-10, 1, "Non synonymous", "YER164W", "CHD1", 4407, 1469, 426, "GGA"],
        *["GAA", "Gly", "Glu", "YPW2699", "Perfetto delitto", 1.002250291],
        *[1.03061431, 1.017382966, 0.0111760346477219, 3, 0.0060192674435766],
        *["YPW54", "Gruber et al. 2012", "High fluo.", 1.07842903, 0.832749787],
        *[0.00474668627738392, 3, 0.0478147199999999, 0.0180925164761533],
    ],
    [
        *["BSA-Seq", 5, 508114, "G", "A", 0.09821428600000004, 0.509433962, 46.408],
        *[9.6e-12, 1, "Non synonymous", "YER164W", "CHD1", 4407, 1469, 908, "GGA"],
        *["GAA", "Gly", "Glu", "YPW2522", "Perfetto delitto", 1.004607871],
        *[1.0566622725, 0.9953935095, 0.00356701235935484, 4, 0.00016599152804778],
        *["YPW54", "Gruber et al. 2012", "High fluo.", 1.07842903, 0.832749787],
        *[0.00474668627738392, 3, 0.0217667574999998, 0.141130653266332],
    ],
    [
        *["BSA-Seq", 5, 461476, "C", "T", 0.964912281, 0.09999999999999998],
        *[-236.5408291, 2.23e-53, 0, "Non synonymous", "YER145C", "FTR1", 1215, 405],
        *[89, "GAA", "AAA", "Glu", "Lys", "YPW3259", "CRISPR 1", 0.9968338675],
        *[0.8987265025, 0.9807692515, 0.00195790178449302, 4, 0.00016599152804778],
        *["YPW2100", "Metzger et al. 2016", "Random", 0.886537396, 0.923860313],
        *[0.00769433411779763, 4, 0.0121891064999999, 0.402906673217501],
    ],
]

_NA7 = ["NA"] * 7
_EMS_ROWS: list[list[Any]] = [
    [
        *["YPW1480", "EXP1", 45300, "chr07", 381004, "chr07_381004", "C", "T"],
        *["EXONIC", "NON.SYNONYMOUS", "NA", "NA", "NA", "NA", "YGL065C", "ALG2"],
        *[90, "GTT", "ATT", "Val", "Ile", 0.958566775, 0.027459571, 3],
    ],
    [
        *["YPW1480", "EXP1", 45300, "chr04", 1518948, "chr04_1518948"],
        *["GTTTTTTTTTTTTTC", "GTTTTTTTTTTTTTTC", "INTERGENIC", "INDEL", "YDR540C"],
        *["YDR541C", "PROMOTER", "TERMINATOR", *_NA7, 0.958566775, 0.027459571, 3],
    ],
    [
        *["YPW1470", "EXP1", 45300, "chrMito", 33779, "chrMito_33779"],
        *["ACCCCCCCCCCT", "ACCCCCCCCCCCT", "INTERGENIC", "INDEL", "NA", "NA"],
        *["TELOMERE", "TELOMERE", *_NA7, 1.035156379, 0.018083331, 4],
    ],
    [
        *["YPW54", "EXP0", 605, "chr05", 506668, "chr05_506668", "G", "A"],
        *["EXONIC", "NON.SYNONYMOUS", "NA", "NA", "NA", "NA", "YER164W", "CHD1"],
        *[426, "GGA", "GAA", "Gly", "Glu", 1.07842903, 0.004746686, 3],
    ],
    [
        *["YPW2109", "EXP2", 54375, "chr01", 1, "chr01_1_230218", "NA", "NA"],
        *["ANEUPLOIDY", "DUPLICATION", "NA", "NA", "NA", "NA", "NA", "NA"],
        *["NA", "NA", "NA", "NA", "NA", 0.894100599, 0.004488983, 4],
    ],
    [
        *["YPW2100", "EXP2", 54375, "chr03", 213674, "chr03_213674", "G", "A"],
        *["MULTIGENIC", "NA", "NA", "NA", "NA", "NA", "NA", "NA"],
        *["NA", "NA", "NA", "NA", "NA", 0.805867328, 0.019987192, 4],
    ],
]


def _save(path: Path, lead: list[list[Any]], rows: list[list[Any]]) -> None:
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.title = m.DATA_SHEET
    for row in [*lead, *rows]:
        sheet.append(row)
    workbook.save(path)


def _single_root(
    tmp_path: Path, header: list[Any] | None = None, rows: list[list[Any]] = _SS_ROWS
) -> Path:
    root = tmp_path / "single"
    (root / "raw").mkdir(parents=True)
    filler = ["x"] * len(m.SINGLE_SITE_HEADER)
    lead = [filler, filler, list(m.SINGLE_SITE_HEADER) if header is None else header]
    _save(root / "raw" / m.SINGLE_SITE_FILENAME, lead, rows)
    return root


def _ems_root(
    tmp_path: Path, header: list[Any] | None = None, rows: list[list[Any]] = _EMS_ROWS
) -> Path:
    root = tmp_path / "ems"
    (root / "raw").mkdir(parents=True)
    columns = list(m.EMS_COLUMNS) if header is None else header
    filler = ["x"] * len(columns)
    _save(root / "raw" / m.EMS_FILENAME, [filler, filler, filler, columns], rows)
    return root


def _retest_root(
    tmp_path: Path,
    rows: list[list[Any]] = _RETEST_ROWS,
    ems_rows: list[list[Any]] = _EMS_ROWS,
) -> Path:
    root = tmp_path / "retest"
    (root / "raw").mkdir(parents=True)
    filler = ["x"] * len(m.SINGLE_SITE_HEADER)
    lead = [filler, filler, list(m.SINGLE_SITE_HEADER)]
    _save(root / "raw" / m.SINGLE_SITE_FILENAME, lead, rows)
    columns = list(m.EMS_COLUMNS)
    ems_lead = [["x"] * len(columns)] * 3 + [columns]
    _save(root / "raw" / m.EMS_FILENAME, ems_lead, ems_rows)
    return root


def test_variant_type_reads_the_released_alleles() -> None:
    assert m.variant_type("G", "A") is VariantType.snv
    assert m.variant_type("AC", "ACC") is VariantType.insertion
    assert m.variant_type("AGC", "AC") is VariantType.deletion
    assert m.variant_type("AG", "TC") is VariantType.substitution


def test_released_cells_are_read_as_text_with_na_kept_apart() -> None:
    assert m._text(4.0) == "4"
    assert m._text(0.5) == "0.5"
    assert m._text(" chr07 ") == "chr07"
    assert m._opt("NA") is None
    assert m._opt("") is None
    assert m._opt(90) == "90"


def test_single_site_store_holds_one_record_per_released_row(tmp_path: Path) -> None:
    root = _single_root(tmp_path)
    dataset = m.PromoterActivitySingleSiteDuveau2021Dataset(root=str(root))
    assert len(dataset) == 2
    record = dataset[0]
    phenotype = record["experiment"]["phenotype"]
    assert phenotype["promoter_activity"] == 0.9349881645
    assert phenotype["promoter_activity_uncertainty"] == 0.00708449869678036
    assert phenotype["promoter_activity_uncertainty_type"] == "sample_sd"
    assert phenotype["n_samples"] == 4
    assert phenotype["sample_unit"] == "biological_replicate"
    assert phenotype["promoter_activity_se"] == pytest.approx(0.00708449869678036 / 2.0)
    assert phenotype["promoter_name"] == "TDH3"
    assert phenotype["promoter_gene"] is None
    assert phenotype["reporter_gene"] == "YFP"
    assert phenotype["readout"] == "flow_cytometry_fluorescence"
    assert phenotype["well_id"] == "YPW3190"
    reporter, variant = record["experiment"]["genotype"]["perturbations"]
    assert reporter["perturbation_type"] == "gene_addition"
    assert reporter["systematic_gene_name"] == "PTDH3-YFP"
    assert reporter["integration_locus"] == "ho"
    assert variant["perturbation_type"] == "locus_variant_call"
    assert variant["systematic_gene_name"] == "YDR270W"
    assert variant["perturbed_gene_name"] == "CCC2"
    assert variant["provenance"] == "engineered"
    call = variant["call"]
    assert (call["reference_sequence"], call["position_start"]) == ("4", 1007833)
    assert call["position_end"] == 1007833
    assert (call["reference_allele"], call["alternate_allele"]) == ("G", "A")
    assert call["variant_type"] == "snv"
    assert call["type_statement"] == "Non synonymous"
    assert call["codon_change"] == "GGG -> GAG"
    assert call["amino_acid_change"] == "Gly -> Glu"
    assert call["codon_number"] == 720
    assert call["frequency_statement"] is None
    assert [gap["field"] for gap in call["provenance_gaps"]] == ["frequency_statement"]
    second = dataset[1]["experiment"]
    assert second["phenotype"]["promoter_activity"] == 1.45950274783333
    assert second["phenotype"]["n_samples"] == 6
    assert second["genotype"]["perturbations"][1]["systematic_gene_name"] == "YGR061C"
    log = json.loads((root / "preprocess" / "dropped_records.json").read_text())
    assert log == {
        "dataset": "PromoterActivitySingleSiteDuveau2021Dataset",
        "source_records": 2,
        "kept_records": 2,
        "dropped_records": 0,
        "rules": [],
    }


def test_reference_is_the_progenitor_at_one_in_ypd_at_30(tmp_path: Path) -> None:
    dataset = m.PromoterActivitySingleSiteDuveau2021Dataset(
        root=str(_single_root(tmp_path))
    )
    record = dataset[0]
    reference = record["reference"]
    assert reference["genome_reference"]["strain"] == "YPW1139"
    assert reference["genome_reference"]["species"] == "Saccharomyces cerevisiae"
    baseline = reference["phenotype_reference"]
    assert baseline["promoter_activity"] == 1.0
    assert baseline["well_id"] == "YPW1139"
    assert baseline["n_samples"] is None
    assert sorted(gap["field"] for gap in baseline["provenance_gaps"]) == [
        "n_samples",
        "promoter_activity_uncertainty",
        "promoter_activity_uncertainty_type",
        "sample_unit",
    ]
    environment = record["experiment"]["environment"]
    assert environment["media"]["base_medium"] == "YPD"
    assert environment["media"]["state"] == "liquid"
    assert environment["temperature"]["value"] == 30.0
    assert reference["environment_reference"] == environment
    assert record["publication"]["doi"] == "10.7554/eLife.67806"


def test_retest_store_holds_one_record_per_file6_ems_strain_on_its_file2_list(
    tmp_path: Path,
) -> None:
    root = _retest_root(tmp_path)
    dataset = m.PromoterActivityEmsRetestDuveau2021Dataset(root=str(root))
    assert len(dataset) == 3
    first = dataset[0]
    phenotype = first["experiment"]["phenotype"]
    assert phenotype["well_id"] == "YPW1480"
    assert phenotype["promoter_activity"] == 0.965819814
    assert phenotype["promoter_activity_uncertainty"] == 0.00454711239295578
    assert phenotype["promoter_activity_uncertainty_type"] == "sample_sd"
    assert phenotype["n_samples"] == 3
    assert first["reference"]["genome_reference"]["strain"] == "YPW1139"
    perturbations = first["experiment"]["genotype"]["perturbations"]
    assert [p["systematic_gene_name"] for p in perturbations] == [
        "PTDH3-YFP",
        "YGL065C",
        "chr04:1518948",
    ]
    assert perturbations[0]["integration_locus"] == "ho"
    assert perturbations[1]["provenance"] == "natural"
    gruber = dataset[1]
    assert gruber["experiment"]["phenotype"]["well_id"] == "YPW54"
    assert gruber["experiment"]["phenotype"]["promoter_activity"] == 1.07842903
    assert (
        gruber["experiment"]["phenotype"]["promoter_activity_uncertainty"]
        == 0.00474668627738392
    )
    assert gruber["reference"]["genome_reference"]["strain"] == "YPW1"
    reporter = gruber["experiment"]["genotype"]["perturbations"][0]
    assert reporter["integration_locus"] == "position 199270 on chromosome I"
    multigenic = dataset[2]["experiment"]
    assert multigenic["phenotype"]["well_id"] == "YPW2100"
    assert multigenic["phenotype"]["promoter_activity"] == 0.886537396
    assert multigenic["phenotype"]["n_samples"] == 4
    site = multigenic["genotype"]["perturbations"][1]
    assert (site["systematic_gene_name"], site["site_kind"]) == (
        "chr03:213674",
        "multigenic",
    )
    log = json.loads((root / "preprocess" / "dropped_records.json").read_text())
    assert log == {
        "dataset": "PromoterActivityEmsRetestDuveau2021Dataset",
        "source_records": 3,
        "kept_records": 3,
        "dropped_records": 0,
        "rules": [],
    }


def test_retest_refuses_a_strain_with_two_file6_readings(tmp_path: Path) -> None:
    rows = [list(row) for row in _RETEST_ROWS]
    rows[2][31] = 0.5
    with pytest.raises(ValueError, match="YPW54 carries more than one File 6 reading"):
        m.PromoterActivityEmsRetestDuveau2021Dataset(
            root=str(_retest_root(tmp_path, rows=rows))
        )


def test_retest_refuses_a_strain_with_no_file2_list(tmp_path: Path) -> None:
    with pytest.raises(
        ValueError, match="YPW1480 has no Supplementary File 2 mutation list"
    ):
        m.PromoterActivityEmsRetestDuveau2021Dataset(
            root=str(_retest_root(tmp_path, ems_rows=_EMS_ROWS[2:]))
        )


def test_single_site_refuses_a_workbook_with_another_header(tmp_path: Path) -> None:
    header = ["Wrong", *m.SINGLE_SITE_HEADER[1:]]
    with pytest.raises(ValueError, match="unexpected Supplementary File 6 header"):
        m.PromoterActivitySingleSiteDuveau2021Dataset(
            root=str(_single_root(tmp_path, header=header))
        )


def test_ems_store_holds_one_record_per_strain_with_every_mutation(
    tmp_path: Path,
) -> None:
    root = _ems_root(tmp_path)
    dataset = m.PromoterActivityEmsDuveau2021Dataset(root=str(root))
    assert len(dataset) == 5
    first = dataset[0]
    assert first["experiment"]["phenotype"]["promoter_activity"] == 0.958566775
    assert (
        first["experiment"]["phenotype"]["promoter_activity_uncertainty"] == 0.027459571
    )
    assert first["experiment"]["phenotype"]["n_samples"] == 3
    assert first["experiment"]["phenotype"]["well_id"] == "YPW1480"
    assert first["reference"]["genome_reference"]["strain"] == "YPW1139"
    reporter, exonic, intergenic = first["experiment"]["genotype"]["perturbations"]
    assert reporter["integration_locus"] == "ho"
    assert exonic["perturbation_type"] == "locus_variant_call"
    assert exonic["systematic_gene_name"] == "YGL065C"
    assert exonic["perturbed_gene_name"] == "ALG2"
    assert exonic["provenance"] == "natural"
    assert exonic["call"]["reference_sequence"] == "chr07"
    assert exonic["call"]["position_start"] == 381004
    assert exonic["call"]["type_statement"] == "EXONIC; NON.SYNONYMOUS"
    assert exonic["call"]["codon_number"] == 90
    assert exonic["call"]["codon_change"] == "GTT -> ATT"
    assert exonic["call"]["amino_acid_change"] == "Val -> Ile"
    assert intergenic["perturbation_type"] == "site_variant_call"
    assert intergenic["systematic_gene_name"] == "chr04:1518948"
    assert intergenic["perturbed_gene_name"] == "chr04_1518948"
    assert intergenic["site_kind"] == "intergenic"
    assert list(intergenic["flanking_systematic_gene_names"]) == ["YDR540C", "YDR541C"]
    assert (
        intergenic["flanking_gene_statement"]
        == "YDR540C (PROMOTER); YDR541C (TERMINATOR)"
    )
    call = intergenic["call"]
    assert call["variant_type"] == "insertion"
    assert (call["position_start"], call["position_end"]) == (1518948, 1518962)
    assert call["reference_allele"] == "GTTTTTTTTTTTTTC"
    assert call["alternate_allele"] == "GTTTTTTTTTTTTTTC"
    assert call["codon_change"] is None
    assert call["codon_number"] is None


def test_ems_site_with_no_named_flank_and_the_gruber_progenitor(tmp_path: Path) -> None:
    dataset = m.PromoterActivityEmsDuveau2021Dataset(root=str(_ems_root(tmp_path)))
    mito = dataset[1]["experiment"]["genotype"]["perturbations"][1]
    assert mito["systematic_gene_name"] == "chrMito:33779"
    assert list(mito["flanking_systematic_gene_names"]) == []
    assert mito["flanking_gene_statement"] == "NA (TELOMERE); NA (TELOMERE)"
    gruber = dataset[2]
    assert gruber["experiment"]["phenotype"]["well_id"] == "YPW54"
    assert gruber["experiment"]["phenotype"]["promoter_activity"] == 1.07842903
    assert gruber["reference"]["genome_reference"]["strain"] == "YPW1"
    assert gruber["reference"]["phenotype_reference"]["well_id"] == "YPW1"
    reporter = gruber["experiment"]["genotype"]["perturbations"][0]
    assert reporter["integration_locus"] == "position 199270 on chromosome I"


def test_ems_aneuploid_and_multigenic_strains_are_stored_with_their_rows(
    tmp_path: Path,
) -> None:
    root = _ems_root(tmp_path)
    dataset = m.PromoterActivityEmsDuveau2021Dataset(root=str(root))
    aneuploid = dataset[3]["experiment"]
    assert aneuploid["phenotype"]["well_id"] == "YPW2109"
    assert aneuploid["phenotype"]["promoter_activity"] == 0.894100599
    assert aneuploid["phenotype"]["promoter_activity_uncertainty"] == 0.004488983
    assert dataset[3]["reference"]["genome_reference"]["strain"] == "YPW1139"
    reporter, gain = aneuploid["genotype"]["perturbations"]
    assert reporter["systematic_gene_name"] == "PTDH3-YFP"
    assert gain == {
        "systematic_gene_name": "chr01:gain_1",
        "perturbed_gene_name": "chr01_1_230218",
        "gene_namespace": "scerevisiae_s288c_sgd_systematic",
        "identifier_mapping": None,
        "provenance": "natural",
        "description": "Called whole-chromosome copy change (aneuploidy) of a strain",
        "perturbation_type": "chromosome_copy_change_call",
        "mechanism_so_id": "SO:0000550",
        "mechanism_so_name": "aneuploid_chromosome",
        "reference_sequence": "chr01",
        "copy_change": {"chromosome": 1, "change": 1},
        "type_statement": "ANEUPLOIDY; DUPLICATION",
        "released_designation": "chr01_1_230218",
    }
    multigenic = dataset[4]["experiment"]
    assert multigenic["phenotype"]["well_id"] == "YPW2100"
    assert multigenic["phenotype"]["promoter_activity"] == 0.805867328
    site = multigenic["genotype"]["perturbations"][1]
    assert site["perturbation_type"] == "site_variant_call"
    assert site["site_kind"] == "multigenic"
    assert site["systematic_gene_name"] == "chr03:213674"
    assert site["perturbed_gene_name"] == "chr03_213674"
    assert list(site["flanking_systematic_gene_names"]) == []
    assert site["flanking_gene_statement"] == "NA (NA); NA (NA)"
    assert site["released_locus_statement"] is None
    call = site["call"]
    assert (call["reference_allele"], call["alternate_allele"]) == ("G", "A")
    assert call["type_statement"] == "MULTIGENIC; NA"
    assert call["variant_type"] == "snv"
    log = json.loads((root / "preprocess" / "dropped_records.json").read_text())
    assert log == {
        "dataset": "PromoterActivityEmsDuveau2021Dataset",
        "source_records": 5,
        "kept_records": 5,
        "dropped_records": 0,
        "rules": [],
    }


def test_ems_refuses_an_aneuploidy_that_is_not_a_duplication(tmp_path: Path) -> None:
    rows = [list(_EMS_ROWS[4])]
    rows[0][9] = "LOSS"
    with pytest.raises(ValueError, match="an ANEUPLOIDY row of type 'LOSS'"):
        m.PromoterActivityEmsDuveau2021Dataset(root=str(_ems_root(tmp_path, rows=rows)))


def test_ems_refuses_a_workbook_missing_a_column(tmp_path: Path) -> None:
    header = [name for name in m.EMS_COLUMNS if name != "GENE.FOCAL"]
    rows = [row[:14] + row[15:] for row in _EMS_ROWS]
    with pytest.raises(
        ValueError, match=r"Supplementary File 2 lacks columns: \['GENE.FOCAL'\]"
    ):
        m.PromoterActivityEmsDuveau2021Dataset(
            root=str(_ems_root(tmp_path, header=header, rows=rows))
        )


def test_ems_refuses_a_strain_with_two_expression_values(tmp_path: Path) -> None:
    rows = [list(row) for row in _EMS_ROWS[:2]]
    rows[1][21] = 0.5
    with pytest.raises(
        ValueError, match="YPW1480 carries more than one expression value"
    ):
        m.PromoterActivityEmsDuveau2021Dataset(root=str(_ems_root(tmp_path, rows=rows)))


def test_ems_refuses_a_mutation_class_it_has_no_leaf_for(tmp_path: Path) -> None:
    rows = [list(_EMS_ROWS[0])]
    rows[0][8] = "PLASMID"
    with pytest.raises(ValueError, match="no leaf for a 'PLASMID' mutation row"):
        m.PromoterActivityEmsDuveau2021Dataset(root=str(_ems_root(tmp_path, rows=rows)))


def test_hooks_the_base_class_requires(tmp_path: Path) -> None:
    dataset = m.PromoterActivitySingleSiteDuveau2021Dataset(
        root=str(_single_root(tmp_path))
    )
    assert dataset.raw_file_names == ["si11.xls"]
    assert dataset.experiment_class.__name__ == "PromoterActivityExperiment"
    assert dataset.reference_class.__name__ == "PromoterActivityExperimentReference"
    assert dataset.preprocess_raw("frame") == "frame"
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()
    assert m.PromoterActivityEmsDuveau2021Dataset.raw_pins == {"si7.xls": m.EMS_SHA256}
    assert m.PromoterActivityEmsRetestDuveau2021Dataset.raw_pins == {
        "si11.xls": m.SINGLE_SITE_SHA256,
        "si7.xls": m.EMS_SHA256,
    }


def test_download_links_the_mirror_file_only_when_the_manifest_carries_the_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    mirror = data_root / m.RAW_DIR_REL
    (mirror / "si").mkdir(parents=True)
    payload = b"a stand-in workbook"
    digest = hashlib.sha256(payload).hexdigest()
    (mirror / m.SINGLE_SITE_REL).write_bytes(payload)
    (mirror / "manifest.json").write_text(
        json.dumps({"files": [{"path": m.SINGLE_SITE_REL, "sha256": digest}]})
    )
    cls = m.PromoterActivitySingleSiteDuveau2021Dataset
    dataset = cls.__new__(cls)
    dataset.root = str(tmp_path / "store")
    with pytest.raises(ManifestPinMismatchError):
        dataset.download()
    assert not osp.exists(dataset.raw_dir)
    monkeypatch.setattr(cls, "raw_pins", {m.SINGLE_SITE_FILENAME: digest})
    dataset.download()
    linked = osp.join(dataset.raw_dir, m.SINGLE_SITE_FILENAME)
    assert osp.islink(linked)
    assert Path(linked).read_bytes() == payload


def test_main_builds_the_three_stores_under_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data_root = tmp_path / "root"
    base = data_root / "data" / "torchcell"
    single = _single_root(tmp_path)
    ems = _ems_root(tmp_path)
    retest = _retest_root(tmp_path)
    base.mkdir(parents=True)
    single.rename(base / "promoter_activity_single_site_duveau2021")
    ems.rename(base / "promoter_activity_ems_duveau2021")
    retest.rename(base / "promoter_activity_ems_retest_duveau2021")
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    m.main()
    out = capsys.readouterr().out
    assert "PromoterActivitySingleSiteDuveau2021Dataset: len = 2" in out
    assert "PromoterActivityEmsDuveau2021Dataset: len = 5" in out
    assert "PromoterActivityEmsRetestDuveau2021Dataset: len = 3" in out


def _library_root() -> str | None:
    data_root = os.environ.get("DATA_ROOT")
    if data_root is None:
        return None
    root = osp.join(data_root, "torchcell-library")
    return root if osp.isdir(osp.join(root, m.CITATION_KEY)) else None


def test_every_sourced_value_is_backed_by_its_verbatim_quote() -> None:
    root = _library_root()
    if root is None:
        pytest.skip("torchcell-library mirror not mounted")
    values = [value for value in vars(m).values() if isinstance(value, SourcedValue)]
    assert len(values) == 16
    for value in values:
        result = audit_sourced_value(value, root)
        assert result.passed, f"{value.value!r}: {result.message}"


@pytest.mark.slow
def test_real_single_site_store_holds_all_41_released_rows(tmp_path: Path) -> None:
    dataset = m.PromoterActivitySingleSiteDuveau2021Dataset(root=str(tmp_path / "s"))
    assert len(dataset) == m.SINGLE_SITE_RELEASED_ROWS == 41
    last = dataset[40]["experiment"]
    assert last["phenotype"]["well_id"] == "YPW2916"
    assert last["phenotype"]["promoter_activity"] == 1.45950274783333


@pytest.mark.slow
def test_real_ems_store_holds_all_97_released_strains(tmp_path: Path) -> None:
    root = tmp_path / "e"
    dataset = m.PromoterActivityEmsDuveau2021Dataset(root=str(root))
    log = json.loads((root / "preprocess" / "dropped_records.json").read_text())
    assert log["source_records"] == m.EMS_RELEASED_STRAINS == 97
    assert (len(dataset), log["dropped_records"], log["rules"]) == (97, 0, [])
    records = [dataset[i] for i in range(len(dataset))]
    mutations = sum(
        len(r["experiment"]["genotype"]["perturbations"]) - 1 for r in records
    )
    assert mutations == m.EMS_RELEASED_MUTATION_ROWS == 1844
    gains = sorted(
        (r["experiment"]["phenotype"]["well_id"], p["copy_change"]["chromosome"])
        for r in records
        for p in r["experiment"]["genotype"]["perturbations"]
        if p["perturbation_type"] == "chromosome_copy_change_call"
    )
    assert gains == [("YPW2109", 1), ("YPW2197", 1), ("YPW2223", 5)]
    gruber = sorted(
        r["experiment"]["phenotype"]["well_id"]
        for r in records
        if r["reference"]["genome_reference"]["strain"] == "YPW1"
    )
    assert gruber == ["YPW102", "YPW134", "YPW135", "YPW54", "YPW89", "YPW94"]


@pytest.mark.slow
def test_real_retest_store_holds_all_40_file6_ems_strains(tmp_path: Path) -> None:
    root = tmp_path / "r"
    dataset = m.PromoterActivityEmsRetestDuveau2021Dataset(root=str(root))
    log = json.loads((root / "preprocess" / "dropped_records.json").read_text())
    assert log["source_records"] == m.RETEST_RELEASED_STRAINS == 40
    assert (len(dataset), log["dropped_records"], log["rules"]) == (40, 0, [])
    records = [dataset[i] for i in range(len(dataset))]
    assert records[0]["experiment"]["phenotype"]["well_id"] == "YPW2140"
    assert records[0]["experiment"]["phenotype"]["promoter_activity"] == 0.774831203
    # The released Collection agrees with the MUT.RUN reading of the EMS store.
    lists = m.ems_mutation_lists(osp.join(root, "raw", m.EMS_FILENAME))
    for record in records:
        strain = record["experiment"]["phenotype"]["well_id"]
        assert record["reference"]["genome_reference"]["strain"] == m.ems_progenitor(
            lists[strain]
        )
        assert len(record["experiment"]["genotype"]["perturbations"]) == 1 + len(
            lists[strain]
        )
