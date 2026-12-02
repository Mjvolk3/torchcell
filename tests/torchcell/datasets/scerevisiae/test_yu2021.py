# tests/torchcell/datasets/scerevisiae/test_yu2021.py
# [[tests.torchcell.datasets.scerevisiae.test_yu2021]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_yu2021.py
"""Yu 2021 loader: the workbook reader, the environments, both builds, the real pins.

The unmarked tests run on a synthetic workbook with the release's layout (the 42
cultures of sheet 1a verbatim, four protein rows, three amino acids), written into
``tmp_path``. The ``data`` tests read the pinned workbook and ``paper.md`` from the
mirrors and assert the released counts and named values.
"""

from __future__ import annotations

import copy
import datetime
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd
import pytest

from torchcell.data import ManifestPinMismatchError
from torchcell.data.experiment_dataset import file_sha256
from torchcell.datamodels.schema import ComponentDefinition, MediaComponentRole
from torchcell.datasets.scerevisiae import yu2021 as y
from torchcell.literature.manifest import ArtifactRecord, Manifest, write_manifest
from torchcell.verification.sourced import ProvenanceGapReason

# --------------------------------------------------------------------------- #
# The synthetic workbook
# --------------------------------------------------------------------------- #
#: Sheet 1a's 14 conditions as released, three cultures each, in sheet order:
#: nitrogen source, dilution rate, glucose.H2O g/L, nitrogen g/L, limiting, C/N,
#: subset, note.
CONDITIONS: tuple[tuple[str, float, float, float, str, int, str, str | None], ...] = (
    ("NH4", 0.05, 7.5, 0.5, "N", 30, "GR", None),
    ("NH4", 0.1, 7.5, 5, "C", 3, "NM", None),
    ("NH4", 0.1, 7.5, 0.5, "N", 30, "GR, NM", None),
    ("NH4", 0.13, 7.5, 0.5, "N", 30, "GR", None),
    ("NH4", 0.18, 7.5, 0.5, "N", 30, "GR", None),
    ("NH4", 0.3, 7.5, 0.5, "N", 30, "GR", None),
    ("NH4", 0.35, 7.5, 0.5, "N", 30, "GR", None),
    ("Gln", 0.1, 7.5, 5.53, "C", 5, "NM", 'labeled "Q" or "Gln"'),
    ("Gln", 0.1, 1.21, 5.53, "C", 3, "NM", 'labeled "Q*" or "Gln*"'),
    ("Gln", 0.1, 6.87, 0.55, "N", 30, "NM", None),
    ("Phe", 0.1, 7.5, 12.35, "C", 3, "NM", None),
    ("Phe", 0.1, 7.5, 1.24, "N", 30, "NM", None),
    ("Ile", 0.1, 7.5, 9.81, "C", 3, "NM", None),
    ("Ile", 0.1, 7.5, 0.98, "N", 30, "NM", None),
)
SAMPLE_IDS = list(range(1, 43))
AA_SAMPLES = [4, 5, 6, 7, 8, 9, *range(22, 43)]
#: accession, Gene cell, protein length.
PROTEINS: tuple[tuple[str, Any, int], ...] = (
    ("D6W196", "SAL1", 494),
    ("O13525", "COQ4", 335),
    ("P35999", datetime.datetime(2020, 10, 1), 772),
    ("A5Z2X5", "YPR010C-A", 72),
)
AMINO_ACIDS = ("Ala", "Gly", "Leu")


def _protein(row: int, sample: int) -> float | int:
    """A distinct value per cell; COQ4 in sample 3 is the release's integer 0."""
    if row == 1 and sample == 3:
        return 0
    return (row + 1) * 100.0 + sample


def _amino_acid(row: int, sample: int) -> float | str:
    """Gly is NA in samples 5 and 6; Leu is NA in all three reference cultures."""
    if (row == 1 and sample in (5, 6)) or (row == 2 and sample in (4, 5, 6)):
        return "NA"
    return (row + 1) * 10.0 + sample / 100.0


def write_workbook(path: Path, **edits: Any) -> Path:
    """Write the synthetic release; ``edits`` maps ``(sheet, row, col)`` to a value."""
    book = openpyxl.Workbook()
    book.remove(book.active)
    a = book.create_sheet(y.SHEET_CONDITIONS)
    a.append([y.SHEET_TITLES[y.SHEET_CONDITIONS]])
    a.append(list(y.CONDITION_HEADER))
    for index, sample in enumerate(SAMPLE_IDS):
        n, d, glc, nconc, limiting, cn, subset, note = CONDITIONS[index // 3]
        a.append(
            [
                sample,
                n,
                d,
                glc,
                nconc,
                limiting,
                cn,
                subset,
                0.02 + sample / 1e3,
                0.3,
                note,
            ]
        )
    b = book.create_sheet(y.SHEET_ABUNDANCE)
    b.append([y.SHEET_TITLES[y.SHEET_ABUNDANCE]])
    b.append(
        [
            *y.ABUNDANCE_ID_HEADER,
            *[f"prot.{s}" for s in SAMPLE_IDS],
            *[f"RNA.{s}" for s in SAMPLE_IDS],
            *y.ANALYSIS_HEADER,
        ]
    )
    for row, (accession, gene, length) in enumerate(PROTEINS):
        b.append(
            [
                accession,
                gene,
                length,
                *[_protein(row, s) for s in SAMPLE_IDS],
                *[0.5 + s for s in SAMPLE_IDS],
                *[1, 1, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            ]
        )
    c = book.create_sheet(y.SHEET_XIA)
    c.append([y.SHEET_TITLES[y.SHEET_XIA]])
    c.append(
        [
            "Accession",
            "Gene",
            "RNA.D01",
            "RNA.D02",
            "prot.D01",
            "prot.D02",
            "XIA.cluster",
        ]
    )
    c.append(["D6W196", "SAL1", 1.0, 2.0, 3.0, "NA", 2])
    d_sheet = book.create_sheet(y.SHEET_AMINO_ACIDS)
    d_sheet.append([y.SHEET_TITLES[y.SHEET_AMINO_ACIDS]])
    d_sheet.append(["AA", *[f"X{s}" for s in AA_SAMPLES]])
    for row, name in enumerate(AMINO_ACIDS):
        d_sheet.append([name, *[_amino_acid(row, s) for s in AA_SAMPLES]])
    e = book.create_sheet(y.SHEET_FLUXES)
    e.append([y.SHEET_TITLES[y.SHEET_FLUXES]])
    e.append(["sample", "qGlucose (mmol/gDW h)", "qO2 (mmol/gDW h)"])
    for sample in SAMPLE_IDS:
        e.append([sample, 1.0, None])
    for (sheet, row, col), value in edits.get("cells", {}).items():
        book[sheet].cell(row=row, column=col, value=value)
    book.save(path)
    return path


@pytest.fixture
def workbook(tmp_path: Path) -> Path:
    """The synthetic release on disk."""
    return write_workbook(tmp_path / y.DATA_FILENAME)


def _edited(tmp_path: Path, sheet: str, row: int, col: int, value: Any) -> Path:
    return write_workbook(tmp_path / y.DATA_FILENAME, cells={(sheet, row, col): value})


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #
def test_read_release_keeps_every_released_cell(workbook: Path) -> None:
    release = y.read_release(workbook)
    y.check_design(release)
    assert [s.sample_id for s in release.samples] == SAMPLE_IDS
    first = release.samples[0]
    assert first.condition_key == ("NH4", 0.05, 7.5, 0.5)
    assert (first.limiting_nutrient, first.c_n_ratio, first.experiment_subset) == (
        "N",
        30.0,
        "GR",
    )
    assert release.samples[21].extra_notes == 'labeled "Q" or "Gln"'
    assert [p.accession for p in release.proteins] == [p[0] for p in PROTEINS]
    assert release.proteins[0].abundance[1] == 101.0
    assert release.proteins[0].abundance[42] == 142.0
    assert release.proteins[1].abundance[3] == 0.0
    assert release.proteins[0].row_number == 3
    assert release.proteins[0].protein_length == 494
    assert release.rna_columns == 42
    assert (release.xia_rows, release.xia_value_columns) == (1, 4)
    assert (release.flux_rows, release.flux_columns) == (42, 2)
    assert release.amino_acid_samples == tuple(AA_SAMPLES)
    assert release.amino_acid_columns[22] == "X22"
    assert release.amino_acid_na_cells == 5
    assert release.amino_acids["Ala"][4] == 10.04
    assert 5 not in release.amino_acids["Gly"]
    assert sorted(release.amino_acids["Leu"]) == AA_SAMPLES[3:]


def test_an_excel_date_gene_cell_is_kept_as_released(workbook: Path) -> None:
    by_accession = {p.accession: p for p in y.read_release(workbook).proteins}
    assert by_accession["P35999"].gene_cell_is_date
    assert by_accession["P35999"].gene_released == "2020-10-01"
    assert not by_accession["D6W196"].gene_cell_is_date
    assert by_accession["D6W196"].gene_released == "SAL1"


@pytest.mark.parametrize(
    ("sheet", "row", "col", "value", "message"),
    [
        (y.SHEET_CONDITIONS, 1, 1, "another title", "pinned title"),
        (y.SHEET_CONDITIONS, 2, 3, "growth rate", "sheet 1a header"),
        (y.SHEET_CONDITIONS, 3, 3, "fast", "expected a number"),
        (y.SHEET_CONDITIONS, 3, 1, 2, "sample ids are not"),
        (y.SHEET_ABUNDANCE, 2, 4, "protein.1", "pinned layout"),
        (y.SHEET_ABUNDANCE, 3, 4, "NA", "sheet 1b row 3 prot.1"),
        (y.SHEET_ABUNDANCE, 3, 4, True, "expected a number"),
        (y.SHEET_ABUNDANCE, 3, 2, 7, "Gene cell is 7"),
        (y.SHEET_ABUNDANCE, 4, 1, "D6W196", "repeats an accession"),
        (y.SHEET_AMINO_ACIDS, 2, 1, "amino acid", "header starts"),
        (y.SHEET_AMINO_ACIDS, 2, 2, "S4", "is not X<sample id>"),
        (y.SHEET_AMINO_ACIDS, 2, 2, "X99", "do not map"),
        (y.SHEET_AMINO_ACIDS, 2, 2, "X5", "do not map"),
        (y.SHEET_AMINO_ACIDS, 4, 1, "Ala", "repeats the amino acid"),
        (y.SHEET_AMINO_ACIDS, 3, 2, "n.d.", "sheet 1d row 3 Ala"),
    ],
)
def test_the_reader_refuses_a_workbook_off_the_pinned_layout(
    tmp_path: Path, sheet: str, row: int, col: int, value: Any, message: str
) -> None:
    path = _edited(tmp_path, sheet, row, col, value)
    with pytest.raises(RuntimeError, match=message):
        y.read_release(path)


def test_check_design_refuses_another_design(workbook: Path) -> None:
    release = y.read_release(workbook)
    with pytest.raises(RuntimeError, match="41 cultures"):
        y.check_design(release.model_copy(update={"samples": release.samples[:41]}))
    one_condition = tuple(
        s.model_copy(update={"dilution_rate_per_hour": 0.1, "nitrogen_source": "NH4"})
        for s in release.samples
    )
    with pytest.raises(RuntimeError, match="conditions, expected 14"):
        y.check_design(release.model_copy(update={"samples": one_condition}))
    with pytest.raises(RuntimeError, match="26 cultures in sheet 1d"):
        y.check_design(
            release.model_copy(
                update={"amino_acid_samples": release.amino_acid_samples[:26]}
            )
        )
    moved = list(release.samples)
    moved[3] = moved[3].model_copy(update={"limiting_nutrient": "N"})
    with pytest.raises(RuntimeError, match="reference sample 4"):
        y.check_design(release.model_copy(update={"samples": tuple(moved)}))


# --------------------------------------------------------------------------- #
# Environment, reference, sourced values
# --------------------------------------------------------------------------- #
def test_fourteen_environments_and_replicates_share_one(workbook: Path) -> None:
    samples = y.read_release(workbook).samples
    dumps = [y.build_environment(s).model_dump_json() for s in samples]
    assert len(set(dumps)) == 14
    assert dumps[0] == dumps[1] == dumps[2]
    assert dumps[3] != dumps[6]

    env = y.build_environment(samples[3])
    assert env.dilution_rate_per_hour == 0.1
    assert env.temperature is not None and env.temperature.value == 30.0
    assert env.aerobicity == "aerobic"
    assert env.perturbations == []
    media = env.media
    assert media.name == (
        "mineral chemostat feed, glucose.H2O 7.5 g/L, NH4 5 g/L (Yu 2021), liquid"
    )
    assert (media.state, media.is_synthetic) == ("liquid", True)
    roles = [c.role for c in media.components]
    assert roles[:2] == [
        MediaComponentRole.carbon_source,
        MediaComponentRole.nitrogen_source,
    ]
    assert len(media.components) == 7
    carbon, nitrogen = media.components[:2]
    assert carbon.compound.name == "glucose monohydrate"
    assert carbon.concentration is not None and carbon.concentration.value == 7.5
    assert nitrogen.definition is ComponentDefinition.composition_deferred
    assert nitrogen.compound.name.startswith("NH4, weighed ammonium salt not named")
    assert nitrogen.concentration is not None and nitrogen.concentration.value == 5.0
    salts = {
        c.compound.name: c.concentration.value
        for c in media.components
        if c.role is MediaComponentRole.bulk_salt and c.concentration is not None
    }
    assert salts == {
        "potassium dihydrogen phosphate": 3.0,
        "magnesium sulfate heptahydrate": 0.5,
    }
    by_name = {c.compound.name: c for c in media.components}
    antifoam = by_name["antifoam (Yu 2021)"].concentration
    assert antifoam is not None and antifoam.value == 0.01
    trace = by_name["trace metals solution (Yu 2021)"]
    assert trace.concentration is not None and trace.concentration.value == 0.1
    assert trace.provenance[0].value == "1 mL/L"


@pytest.mark.parametrize(
    ("index", "name", "inchikey", "g_per_l"),
    [
        (21, "L-glutamine", "ZDXPYRJPNDTMRX-VKHMYHEASA-N", 5.53),
        (30, "L-phenylalanine", "COLNVLDHVKWLRT-QMMMGPOBSA-N", 12.35),
        (39, "L-isoleucine", "AGPKZVBTJJNPAG-WHFBIAKZSA-N", 0.98),
    ],
)
def test_amino_acid_nitrogen_sources_resolve(
    workbook: Path, index: int, name: str, inchikey: str, g_per_l: float
) -> None:
    sample = y.read_release(workbook).samples[index]
    nitrogen = y.nitrogen_component(sample)
    assert nitrogen.compound.name == name
    assert nitrogen.compound.inchikey == inchikey
    assert nitrogen.definition is ComponentDefinition.defined
    assert nitrogen.concentration is not None
    assert nitrogen.concentration.value == g_per_l


def test_reference_genome_is_the_deposited_cenpk_assembly() -> None:
    genome = y.reference_genome()
    assert genome.strain == "CEN.PK113-7D"
    assert genome.assembly_set == "scerevisiae_CENPK113-7D_ASM257140v2"
    assert genome.assembly_accession == "GCA_002571405.2"
    assert genome.ploidy == "haploid"
    pub = y.publication()
    assert pub.doi == "10.7554/eLife.65722"
    assert pub.doi_url == "https://doi.org/10.7554/eLife.65722"


def test_sourced_values_name_their_pinned_artifacts() -> None:
    for name, value in y.SOURCED_VALUES.items():
        provenance = value.provenance
        assert provenance.citation_key == y.CITATION_KEY, name
        if provenance.source_uri == y.PAPER_MD:
            assert provenance.sha256 == y.PAPER_MD_SHA256
            assert value.quote in y.PAPER_QUOTES.values(), name
        else:
            assert provenance.source_uri == y.DATA_MIRROR_RELPATH
            assert provenance.sha256 == y.DATA_SHA256
            assert value.quote in y.SHEET_TITLES.values(), name
    assert y.SOURCED_VALUES["temperature_c"].value == 30.0
    assert y.SOURCED_VALUES["protein_unit"].value == "fmol/mgDW"
    assert y.SOURCED_VALUES["amino_acid_unit"].value == "µmol/gDW"


# --------------------------------------------------------------------------- #
# Phenotypes
# --------------------------------------------------------------------------- #
def test_a_protein_record_is_one_culture_and_the_reference_a_mean(
    workbook: Path,
) -> None:
    release = y.read_release(workbook)
    record = y.protein_phenotype(release.proteins, 3)
    assert record.protein_abundance == {
        "D6W196": 103.0,
        "O13525": 0.0,
        "P35999": 303.0,
        "A5Z2X5": 403.0,
    }
    assert record.n_replicates == dict.fromkeys(record.protein_abundance, 1)
    assert record.replicate_id == "3"
    assert record.protein_abundance_se is None
    assert record.measurement_type == y.PROTEIN_MEASUREMENT_TYPE
    assert [g.reason for g in record.provenance_gaps] == [
        ProvenanceGapReason.not_applicable_single_measurement
    ]

    reference = y.protein_reference_phenotype(release.proteins)
    assert reference.protein_abundance == {
        "D6W196": 105.0,
        "O13525": 205.0,
        "P35999": 305.0,
        "A5Z2X5": 405.0,
    }
    assert set(reference.n_replicates.values()) == {3}
    assert reference.replicate_id is None
    assert [g.reason for g in reference.provenance_gaps] == [
        ProvenanceGapReason.not_reported_by_primary
    ]


def test_an_amino_acid_na_is_an_absent_key(workbook: Path) -> None:
    levels = y.read_release(workbook).amino_acids
    five = y.amino_acid_phenotype(levels, 5)
    assert five.metabolite_level == {"Ala": 10.05}
    assert five.n_replicates == {"Ala": 1}
    assert five.replicate_id == "5"
    assert five.target_metabolite_ids is None
    seven = y.amino_acid_phenotype(levels, 7)
    assert seven.metabolite_level == {"Ala": 10.07, "Gly": 20.07, "Leu": 30.07}

    reference = y.amino_acid_reference_phenotype(levels, list(seven.metabolite_level))
    assert reference.metabolite_level == {"Ala": pytest.approx(10.05), "Gly": 20.04}
    assert reference.n_replicates == {"Ala": 3, "Gly": 1}
    assert reference.replicate_id is None
    assert reference.metabolite_level_se is None


def test_release_accounting_counts_stored_and_unstored(workbook: Path) -> None:
    accounting = y.release_accounting(y.read_release(workbook))
    assert accounting["stored"] == {
        "proteome_records": 42,
        "proteome_protein_rows": 4,
        "proteome_cells": 168,
        "proteome_zero_cells": 1,
        "amino_acid_records": 27,
        "amino_acid_rows": 3,
        "amino_acid_cells": 76,
    }
    unstored = accounting["not_stored"]
    assert [entry.get("culture_profiles") for entry in unstored] == [
        42,
        42,
        42,
        4,
        None,
        None,
    ]
    assert unstored[4]["cells"] == 5
    assert all(entry["reason"] for entry in unstored)


# --------------------------------------------------------------------------- #
# End-to-end builds on the synthetic workbook
# --------------------------------------------------------------------------- #
def test_process_builds_one_proteome_record_per_culture(tmp_path: Path) -> None:
    root = tmp_path / "proteome_yu2021"
    (root / "raw").mkdir(parents=True)
    write_workbook(root / "raw" / y.DATA_FILENAME)

    dataset = y.ProteomeYu2021Dataset(root=str(root))
    assert len(dataset) == y.EXPECTED_PROTEOME_RECORDS == 42
    items = [dataset.transform_item(dataset[i]) for i in range(len(dataset))]
    assert [i["experiment"].phenotype.replicate_id for i in items] == [
        str(s) for s in SAMPLE_IDS
    ]
    assert {len(i["experiment"].genotype.perturbations) for i in items} == {0}
    assert items[41]["experiment"].phenotype.protein_abundance["A5Z2X5"] == 442.0
    assert items[2]["experiment"].phenotype.protein_abundance["O13525"] == 0.0
    assert len({i["experiment"].environment.model_dump_json() for i in items}) == 14
    reference = items[0]["reference"]
    assert reference.phenotype_reference.protein_abundance["D6W196"] == 105.0
    assert reference.environment_reference == items[3]["experiment"].environment
    assert reference.genome_reference.strain == "CEN.PK113-7D"
    assert items[0]["publication"].doi == y.PAPER_DOI
    assert list(dataset.gene_set) == sorted(p[0] for p in PROTEINS)
    assert dataset.experiment_class.__name__ == "ProteinAbundanceExperiment"
    assert dataset.reference_class.__name__ == "ProteinAbundanceExperimentReference"
    assert dataset.organism.value == "scerevisiae"
    assert dataset.preprocess_raw("frame") == "frame"
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()
    dataset.close_lmdb()

    preprocess = Path(dataset.preprocess_dir)
    records = pd.read_csv(preprocess / "records.csv")
    assert len(records) == 42
    assert records.loc[records["is_reference_condition"], "sample_id"].tolist() == [
        4,
        5,
        6,
    ]
    assert set(records["n_keys"]) == {4}
    identifiers = pd.read_csv(preprocess / "protein_identifiers.csv")
    assert identifiers["accession"].tolist() == [p[0] for p in PROTEINS]
    dated = identifiers[identifiers["gene_cell_is_date"]]
    assert dated["gene_released"].tolist() == ["2020-10-01"]
    accounting = json.loads((preprocess / "release_accounting.json").read_text())
    assert accounting["stored"]["proteome_records"] == 42
    assert accounting["source"]["sha256"] == y.DATA_SHA256


def test_process_builds_one_amino_acid_record_per_released_culture(
    tmp_path: Path,
) -> None:
    root = tmp_path / "amino_acid_yu2021"
    (root / "raw").mkdir(parents=True)
    write_workbook(root / "raw" / y.DATA_FILENAME)

    dataset = y.AminoAcidYu2021Dataset(root=str(root))
    assert len(dataset) == y.EXPECTED_AMINO_ACID_RECORDS == 27
    items = [dataset.transform_item(dataset[i]) for i in range(len(dataset))]
    assert [i["experiment"].phenotype.replicate_id for i in items] == [
        str(s) for s in AA_SAMPLES
    ]
    assert [len(i["experiment"].phenotype.metabolite_level) for i in items[:4]] == [
        2,
        1,
        1,
        3,
    ]
    assert items[26]["experiment"].phenotype.metabolite_level["Leu"] == 30.42
    assert items[3]["reference"].phenotype_reference.n_replicates == {
        "Ala": 3,
        "Gly": 1,
    }
    assert items[1]["reference"].phenotype_reference.n_replicates == {"Ala": 3}
    assert len({i["experiment"].environment.model_dump_json() for i in items}) == 9
    assert len(dataset.gene_set) == 0
    assert dataset.experiment_class.__name__ == "MetaboliteExperiment"
    assert dataset.reference_class.__name__ == "MetaboliteExperimentReference"
    assert dataset.organism.value == "scerevisiae"
    dataset.close_lmdb()

    records = pd.read_csv(Path(dataset.preprocess_dir) / "records.csv")
    assert records["sheet_1d_column"].tolist() == [f"X{s}" for s in AA_SAMPLES]
    assert records["n_keys"].sum() == 76


# --------------------------------------------------------------------------- #
# download(): the manifest pin and the linked file
# --------------------------------------------------------------------------- #
def _deposit(data_root: Path, recorded_sha: str | None = None) -> Path:
    """A raw mirror holding the synthetic workbook and a manifest recording it."""
    mirror = y.raw_mirror_dir(str(data_root))
    (mirror / "data").mkdir(parents=True)
    path = write_workbook(mirror / y.DATA_MIRROR_RELPATH)
    sha = file_sha256(path)
    write_manifest(
        mirror,
        Manifest(
            citation_key=y.CITATION_KEY,
            files=[
                ArtifactRecord(
                    path=y.DATA_MIRROR_RELPATH,
                    role="raw_data",
                    bytes=path.stat().st_size,
                    sha256=recorded_sha or sha,
                )
            ],
        ),
    )
    return path


def test_download_links_the_mirrored_workbook_after_the_manifest_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data_root"
    source = _deposit(data_root)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    monkeypatch.setattr(y, "DATA_SHA256", file_sha256(source))

    dataset = y.ProteomeYu2021Dataset(root=str(tmp_path / "store"))
    linked = Path(dataset.raw_dir) / y.DATA_FILENAME
    assert linked.is_symlink() and linked.resolve() == source.resolve()
    assert dataset.raw_file_names == [y.DATA_FILENAME]
    assert len(dataset) == 42
    dataset.close_lmdb()
    assert y.manifest_sha256(str(data_root), y.DATA_MIRROR_RELPATH) == y.DATA_SHA256
    with pytest.raises(KeyError, match="not in the raw-mirror manifest"):
        y.manifest_sha256(str(data_root), "data/other.xlsx")


def test_download_refuses_a_manifest_recording_another_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data_root"
    _deposit(data_root, recorded_sha=hashlib.sha256(b"other bytes").hexdigest())
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    with pytest.raises(ManifestPinMismatchError):
        y.AminoAcidYu2021Dataset(root=str(tmp_path / "store"))


def test_download_refuses_a_mirror_without_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data_root"
    source = _deposit(data_root, recorded_sha=y.DATA_SHA256)
    source.unlink()
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    with pytest.raises(RuntimeError, match="missing from mirror"):
        y.AminoAcidYu2021Dataset(root=str(tmp_path / "store"))


# --------------------------------------------------------------------------- #
# The real release (--data)
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    data_root = os.environ.get("DATA_ROOT")
    if not data_root:
        pytest.skip("DATA_ROOT is not set")
    return data_root


def _real_workbook() -> Path:
    path = y.raw_mirror_dir(_data_root()) / y.DATA_MIRROR_RELPATH
    if not path.is_file():
        pytest.skip(f"raw mirror not deposited: {path}")
    return path


@pytest.mark.data
def test_real_pins_and_quotes_are_verbatim_in_their_artifacts() -> None:
    path = _real_workbook()
    assert file_sha256(path) == y.DATA_SHA256
    assert y.manifest_sha256(_data_root(), y.DATA_MIRROR_RELPATH) == y.DATA_SHA256
    paper = Path(_data_root()) / y.LIBRARY_DIR_REL / y.PAPER_MD
    if not paper.is_file():
        pytest.skip(f"paper OCR not in the library mirror: {paper}")
    assert file_sha256(paper) == y.PAPER_MD_SHA256
    text = paper.read_text(encoding="utf-8")
    for name, quote in y.PAPER_QUOTES.items():
        assert quote in text, name


@pytest.mark.data
def test_real_release_counts_and_named_values() -> None:
    release = y.read_release(_real_workbook())
    y.check_design(release)
    accounting = y.release_accounting(release)
    assert accounting["stored"] == {
        "proteome_records": 42,
        "proteome_protein_rows": 3127,
        "proteome_cells": 131334,
        "proteome_zero_cells": 3697,
        "amino_acid_records": 27,
        "amino_acid_rows": 18,
        "amino_acid_cells": 467,
    }
    assert release.amino_acid_na_cells == 19
    assert release.amino_acid_samples == tuple(AA_SAMPLES)
    assert (release.rna_columns, release.xia_rows, release.xia_value_columns) == (
        42,
        2235,
        18,
    )
    assert (release.flux_rows, release.flux_columns) == (42, 13)
    for index, sample in enumerate(release.samples):
        n, d, glc, nconc, limiting, cn, subset, note = CONDITIONS[index // 3]
        assert sample.condition_key == (n, d, glc, nconc)
        assert (sample.limiting_nutrient, sample.c_n_ratio) == (limiting, cn)
        assert (sample.experiment_subset, sample.extra_notes) == (subset, note)
    assert release.samples[0].total_rna_g_per_gdw == 0.021734
    assert release.samples[41].total_protein_g_per_gdw == 0.42361575

    by_accession = {p.accession: p for p in release.proteins}
    sal1 = by_accession["D6W196"]
    assert (sal1.gene_released, sal1.protein_length, sal1.row_number) == (
        "SAL1",
        494,
        3,
    )
    assert sal1.abundance[1] == 4.8402335518054
    assert sal1.abundance[4] == 8.08860429109122
    assert by_accession["O13525"].abundance[3] == 0.0
    assert by_accession["Q9URQ5"].abundance[1] == 511.128049492812
    dated = [p for p in release.proteins if p.gene_cell_is_date]
    assert [(p.accession, p.gene_released, p.row_number) for p in dated] == [
        ("P35999", "2020-10-01", 1047)
    ]

    record = y.protein_phenotype(release.proteins, 4)
    assert len(record.protein_abundance) == 3127
    assert record.protein_abundance["O13297"] == 198.678217812311
    reference = y.protein_reference_phenotype(release.proteins)
    assert reference.protein_abundance["D6W196"] == pytest.approx(
        (8.08860429109122 + 7.26579954635322 + 7.83157472564552) / 3
    )

    assert list(release.amino_acids)[:5] == ["Ala", "Arg", "Asn", "Asp", "Gln"]
    assert release.amino_acids["Ala"][4] == 38.5578747678019
    assert release.amino_acids["Gln"][22] == 249.424098006894
    assert sorted(set(AA_SAMPLES) - set(release.amino_acids["Leu"]))[:6] == [
        4,
        5,
        6,
        7,
        8,
        9,
    ]
    four = y.amino_acid_phenotype(release.amino_acids, 4)
    assert len(four.metabolite_level) == 17
    assert four.metabolite_level["Gly"] == pytest.approx(2.38, abs=0.01)
    ref = y.amino_acid_reference_phenotype(
        release.amino_acids, list(four.metabolite_level)
    )
    assert ref.n_replicates["Gly"] == 1
    assert ref.n_replicates["Ala"] == 3
    assert (
        len({y.build_environment(s).model_dump_json() for s in release.samples}) == 14
    )


# --------------------------------------------------------------------------- #
# verify_build on the synthetic stores
# --------------------------------------------------------------------------- #
PROTEIN_GATE_NAMES = [
    "structural",
    "count",
    "orf_uniqueness",
    "value_fidelity",
    "se_nonnegative",
    "reference_finite",
    "measurement_type_consistent",
    "replicate_id_names_one_replicate",
]
METABOLITE_GATE_NAMES = [
    "structural",
    "count",
    "genotype_uniqueness",
    "value_fidelity",
    "se_nonnegative",
    "reference_finite",
    "measurement_type_consistent",
]
RELEASE_RULE_NAMES = [
    "one_record_per_released_culture",
    "values_match_release",
    "environment_is_the_released_culture_condition",
    "reference_is_the_reference_culture_mean",
    "every_genotype_is_the_unedited_strain",
]


def _build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cls: type[Any], name: str
) -> Path:
    """Build one synthetic store at ``<tmp>/data/torchcell/<name>``, pinned to itself.

    The workbook is written once and copied, so two stores hold the same bytes (a
    rewritten workbook carries its own timestamp).
    """
    root = tmp_path / "data" / "torchcell" / name
    (root / "raw").mkdir(parents=True)
    shared = tmp_path / y.DATA_FILENAME
    if not shared.exists():
        write_workbook(shared)
    source = root / "raw" / y.DATA_FILENAME
    shutil.copyfile(shared, source)
    monkeypatch.setattr(y, "DATA_SHA256", file_sha256(str(source)))
    cls(root=str(root)).close_lmdb()
    return root


def _results(report: Any) -> dict[str, Any]:
    return {result.name: result for result in report.results}


def test_verify_build_passes_the_proteome_store_and_names_every_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _build(tmp_path, monkeypatch, y.ProteomeYu2021Dataset, "proteome_yu2021")
    report = y.verify_build(str(root))
    # No sibling store beside it, so no L4 is added.
    assert [r.name for r in report.results] == PROTEIN_GATE_NAMES + RELEASE_RULE_NAMES
    assert report.passed
    assert report.dataset_name == "proteome_yu2021"
    assert report.provenance.sha256 == y.DATA_SHA256
    results = _results(report)
    assert results["count"].details == {"observed": 42, "expected": 42}
    assert results["one_record_per_released_culture"].details == {
        "n_records": 42,
        "n_released": 42,
    }
    # 42 cultures x the 4 synthetic protein rows.
    assert results["values_match_release"].details == {
        "n_stored_cells": 168,
        "n_released_cells": 168,
        "n_bad_records": 0,
    }


def test_verify_build_pairs_the_two_stores_at_l4(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _build(tmp_path, monkeypatch, y.ProteomeYu2021Dataset, "proteome_yu2021")
    root = _build(tmp_path, monkeypatch, y.AminoAcidYu2021Dataset, "amino_acid_yu2021")
    report = y.verify_build(str(root), data_root=str(tmp_path))
    assert [r.name for r in report.results] == (
        METABOLITE_GATE_NAMES + RELEASE_RULE_NAMES + ["paired_store_cultures_agree"]
    )
    assert report.passed
    results = _results(report)
    assert results["genotype_uniqueness"].details["n_strains"] == 27
    # 76 measured cells: the synthetic sheet 1d writes NA in the rest.
    assert results["values_match_release"].details["n_stored_cells"] == 76
    paired = results["paired_store_cultures_agree"]
    assert paired.level.name == "L4"
    assert paired.details == {"n_shared": 27, "differing": []}
    # The proteome store sees the same 27 shared cultures from its side.
    other = y.verify_build(str(root.parent / "proteome_yu2021"))
    assert _results(other)["paired_store_cultures_agree"].details["n_shared"] == 27


def test_verify_build_refuses_a_root_that_is_neither_store(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="is not a Yu 2021 store"):
        y.verify_build(str(tmp_path / "proteome_messner2021"))


def _record(sample: int, value: float, rate: float) -> dict[str, Any]:
    return {
        "experiment": {
            "phenotype": {
                "replicate_id": str(sample),
                "metabolite_level": {"A": value},
            },
            "environment": {"dilution_rate_per_hour": rate},
            "genotype": {"perturbations": []},
        }
    }


def test_paired_cultures_names_a_culture_whose_environments_differ() -> None:
    ours = [_record(4, 1.0, 0.1), _record(5, 1.0, 0.1), _record(7, 1.0, 0.2)]
    theirs = [_record(4, 9.0, 0.1), _record(5, 9.0, 0.3), _record(8, 9.0, 0.2)]
    result = y.check_paired_cultures(ours, theirs)
    assert result.passed is False
    assert result.details == {"n_shared": 2, "differing": ["5"]}
    # No shared culture is a failure, not a vacuous pass.
    assert y.check_paired_cultures(ours[2:], theirs[2:]).passed is False


def test_release_rules_fail_on_a_store_that_departs_from_the_workbook(
    workbook: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _build(tmp_path, monkeypatch, y.AminoAcidYu2021Dataset, "amino_acid_yu2021")
    from torchcell.verification.runners import load_records

    records = load_records(str(root))
    release = y.read_release(workbook)
    records = records[1:]  # a culture is missing
    # Records share interned sub-objects, so the edited record is its own copy.
    first = records[0] = copy.deepcopy(records[0])
    key = next(iter(first["experiment"]["phenotype"]["metabolite_level"]))
    first["experiment"]["phenotype"]["metabolite_level"][key] += 1.0
    first["reference"]["phenotype_reference"]["metabolite_level"][key] += 1.0
    first["experiment"]["environment"]["dilution_rate_per_hour"] = 9.0
    first["experiment"]["genotype"]["perturbations"] = [{"systematic_gene_name": "X"}]
    results = {
        r.name: r
        for r in y.check_values_match_release(records, release, "metabolite_level")
    }
    assert [r.passed for r in results.values()] == [False] * 5
    assert results["one_record_per_released_culture"].details == {
        "n_records": 26,
        "n_released": 27,
    }
    assert results["values_match_release"].details["n_bad_records"] == 1
    assert results["environment_is_the_released_culture_condition"].details == {
        "n_bad": 1
    }
    assert results["reference_is_the_reference_culture_mean"].details == {"n_bad": 1}
    assert results["every_genotype_is_the_unedited_strain"].details == {
        "n_perturbed": 1
    }
