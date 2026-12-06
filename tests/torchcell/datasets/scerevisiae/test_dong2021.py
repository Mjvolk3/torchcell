# tests/torchcell/datasets/scerevisiae/test_dong2021.py
# [[tests.torchcell.datasets.scerevisiae.test_dong2021]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_dong2021.py
"""Dong 2021 loader: the twelve released libraries, their guides, host, medium and TPM.

The load-bearing tests build the dataset from the sha256-pinned raw mirror and assert
the exact record count, the exact released count of named genes and the TPM computed
from the release's own lengths; those are marked ``data``. Everything else is pure, plus
two mirror-backed audits (Table S2 and the verbatim quotes) that skip when the mirror is
not mounted.
"""

from __future__ import annotations

import os
import os.path as osp
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from torchcell.datamodels.media import MEDIA_LIBRARY, SED_MET_URA_G418
from torchcell.datamodels.schema import ReleasedIdentifierPerturbation, ReleasedKind
from torchcell.datasets.scerevisiae import dong2021 as m
from torchcell.literature.manifest import ArtifactRecord, Manifest
from torchcell.verification.sourced import SourcedValue, audit_sourced_value

DATA_ROOT = os.environ.get("DATA_ROOT")
_MIRROR = Path(DATA_ROOT, m.RAW_DIR_REL) if DATA_ROOT else None
_LIBRARY = Path(DATA_ROOT, "torchcell-library") if DATA_ROOT else None


def _mirror_file(relpath: str) -> Path | None:
    """The mirror copy of one pinned raw file, or None when the mirror is absent."""
    if _MIRROR is None:
        return None
    path = _MIRROR / relpath
    return path if path.exists() else None


# --------------------------------------------------------------------------- #
# The release's shape, as the loader pins it
# --------------------------------------------------------------------------- #
def test_the_release_is_twelve_libraries_over_7127_gene_rows() -> None:
    assert m.N_RELEASED_GENES == 7127
    assert m.N_RELEASED_LIBRARIES == 12
    assert m.LIBRARY_COLUMNS == [
        "WT-1",
        "WT-2",
        "WT-3",
        "R1-1",
        "R1-2",
        "R1-3",
        "R2-1",
        "R2-2",
        "R2-3",
        "R3-1",
        "R3-2",
        "R3-3",
    ]
    assert len(m.LIBRARY_COLUMNS) == m.N_RELEASED_LIBRARIES
    assert m.N_REPLICATES.value == 3
    assert "Biological triplicates of each strain" in m.N_REPLICATES.quote


def test_each_round_accumulates_the_cassettes_of_the_rounds_before_it() -> None:
    assert [(prefix, targets) for prefix, _, targets in m.STRAIN_ROUNDS] == [
        ("WT", ()),
        ("R1", ("SNZ3",)),
        ("R2", ("SNZ3", "RFC4")),
        ("R3", ("SNZ3", "RFC4", "RPS18B")),
    ]
    assert m.ROUND_1.value == "SNZ3"
    assert "Strain R1 was constructed by integrating the SNZ3a" in m.ROUND_1.quote
    assert m.ROUND_2.value == "RFC4" and "RFC4a expression cassette" in m.ROUND_2.quote
    assert m.ROUND_3.value == "RPS18B"
    assert "RPS18Ba expression cassette into strain R2" in m.ROUND_3.quote


def test_the_genotype_is_released_names_with_the_magic_activation_construct() -> None:
    """A target is the common name the paper writes, so it is a released identifier of
    kind ``crispr_activation`` (#1045) carrying the dLbCas12a-VP construct; the WT host
    carries no perturbation at all.
    """
    dataset = m.RnaseqDong2021Dataset.__new__(m.RnaseqDong2021Dataset)
    assert m.RnaseqDong2021Dataset._genotype(dataset, ()).perturbations == []
    genotype = m.RnaseqDong2021Dataset._genotype(dataset, ("SNZ3", "RFC4", "RPS18B"))
    assert genotype.systematic_gene_names == ["RFC4", "RPS18B", "SNZ3"]
    for perturbation in genotype.perturbations:
        assert isinstance(perturbation, ReleasedIdentifierPerturbation)
        assert perturbation.released_kind is ReleasedKind.crispr_activation
        assert perturbation.mechanism_so == ("SO:0001998", "sgRNA")
        assert perturbation.crispr is not None
        assert perturbation.crispr.effector == m.ACTIVATION_EFFECTOR == "dLbCas12a-VP"
        assert perturbation.crispr.n_guides == 1


def test_only_the_targets_with_one_table_s2_guide_store_a_spacer() -> None:
    """RFC4 and RPS18B have exactly one Activation guide in Table S2, so each record
    stores that spacer; SNZ3's cassette is named without saying which of the seven
    SNZ3-SNO3 guides it carries, so its spacer stays None.
    """
    assert m.TABLE_S2_GUIDES == {
        "RFC4": ("Sg581", "tctcatcattggacatgttgttt"),
        "RPS18B": ("Sg635", "ctggggccatccaagctcatcct"),
    }
    assert m.activation_construct("RFC4").guide_sequence == "tctcatcattggacatgttgttt"
    assert m.activation_construct("RPS18B").guide_sequence == "ctggggccatccaagctcatcct"
    assert m.activation_construct("SNZ3").guide_sequence is None
    assert m.activation_perturbation("RFC4").strain_label == "Sg581"
    assert m.activation_perturbation("SNZ3").strain_label is None
    assert "several different SgRNAs activating the same target" in (
        m.SNZ3_GUIDE_UNSTATED.quote
    )


# --------------------------------------------------------------------------- #
# Host and environment
# --------------------------------------------------------------------------- #
def test_the_host_is_the_shared_baid_background_plus_the_biosensor_cassette() -> None:
    background = m.biosensor_background()
    assert background.name == "bAID6-SAM-VP16" == m.HOST_STRAIN.value
    assert background.parents == ["bAID6"]
    assert background.ploidy == "haploid"
    assert [cassette.name for cassette in background.integrations] == [
        "Delta::KanMX-[dLbCpf1-VP]-[Csy4]-[dSpCas9-RD1152]-[SaCas9]",
        "X4::[ADH1p-MetJ-VP16]-[metO-CYC1p-mVenus]",
    ]
    biosensor = background.integrations[-1]
    assert biosensor.locus == "X4"
    assert biosensor.marker is None
    assert biosensor.elements == ["ADH1p-MetJ-VP16", "metO-CYC1p-mVenus"]
    assert biosensor.placement is None
    assert [gap.field for gap in biosensor.provenance_gaps] == ["placement"]
    assert "integrated into the X4 locus" in m.BIOSENSOR_CASSETTE.quote
    assert "BY4742-iAID6" in m.BAID6_PARENT.quote


def test_the_genome_reference_states_the_host_and_the_s288c_assembly() -> None:
    dataset = m.RnaseqDong2021Dataset.__new__(m.RnaseqDong2021Dataset)
    reference = m.RnaseqDong2021Dataset._genome_reference(dataset)
    assert reference.strain == "bAID6-SAM-VP16"
    assert reference.background.name == reference.strain
    assert reference.species == "Saccharomyces cerevisiae"


def test_the_environment_is_the_sam_screening_medium_at_30c() -> None:
    dataset = m.RnaseqDong2021Dataset.__new__(m.RnaseqDong2021Dataset)
    environment = m.RnaseqDong2021Dataset._environment(dataset)
    assert environment.media is SED_MET_URA_G418
    assert MEDIA_LIBRARY["SED_MET_URA_G418"] is SED_MET_URA_G418
    assert environment.perturbations == []
    assert environment.temperature is not None
    assert environment.temperature.value == 30.0
    assert environment.aerobicity is None
    assert [gap.field for gap in environment.provenance_gaps] == ["aerobicity"]
    assert environment.provenance_gaps[0].reason == "not_reported_by_primary"
    assert [c.compound.name for c in SED_MET_URA_G418.components] == [
        "yeast nitrogen base (w/o amino acids)",
        "monosodium L-glutamate",
        "CSM-MET-URA (complete supplement mixture minus methionine and uracil)",
        "D-glucose",
        "G418 (geneticin)",
    ]
    assert [d.name for d in SED_MET_URA_G418.dropouts] == ["L-methionine", "uracil"]
    assert "SED-MET-URA/G418" in m.MEDIUM.quote


# --------------------------------------------------------------------------- #
# The computed value
# --------------------------------------------------------------------------- #
def test_tpm_is_counts_per_base_scaled_to_one_million() -> None:
    counts = np.array([10.0, 20.0, 0.0], dtype=np.float64)
    lengths = np.array([100.0, 1000.0, 50.0], dtype=np.float64)
    values = m.tpm(counts, lengths)
    assert values.sum() == pytest.approx(1e6)
    assert values.tolist() == pytest.approx(
        [833333.3333333334, 166666.66666666669, 0.0]
    )
    assert m.MEASUREMENT_TYPE == "rnaseq_tpm_from_released_counts"


def test_a_library_phenotype_keeps_the_released_counts_and_its_mapped_reads() -> None:
    phenotype = m.library_phenotype(
        ["A", "B"],
        np.array([10, 20], dtype=np.int64),
        np.array([100.0, 1000.0], dtype=np.float64),
        1234,
        "WT-1",
    )
    assert phenotype.expression_count == {"A": 10, "B": 20}
    assert phenotype.n_mapped_reads == 1234
    assert phenotype.replicate_id == "WT-1"
    assert phenotype.measurement_type == m.MEASUREMENT_TYPE
    assert phenotype.provenance_gaps == []


def test_the_reference_is_the_wt_mean_with_a_typed_mapped_reads_gap() -> None:
    reference = m.wt_reference_phenotype(
        ["A", "B"],
        np.array([[10, 20, 30], [1, 2, 3]], dtype=np.int64),
        np.array([100.0, 1000.0], dtype=np.float64),
    )
    assert reference.expression_count == {"A": 20, "B": 2}
    assert reference.replicate_id is None
    assert reference.n_mapped_reads is None
    gap = reference.provenance_gaps[0]
    assert gap.field == "n_mapped_reads"
    assert gap.reason == "not_applicable_single_measurement"
    assert "mean over the three WT libraries" in str(gap.note)


# --------------------------------------------------------------------------- #
# Table S2 parsing and its audit
# --------------------------------------------------------------------------- #
def _docx(path: Path, paragraphs: list[str]) -> Path:
    """A minimal .docx carrying the given paragraphs, for the parser's failure cases."""
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "word/document.xml", f"<w:document><w:body>{body}</w:body></w:document>"
        )
    return path


def _table_s2_paragraphs(rows: list[tuple[str, str, str, str]]) -> list[str]:
    return [
        "Supplementary Table S2. SgRNAs used in this study",
        "SgRNA",
        "Target",
        "Mode",
        "Sequence (5’3’)",
        *[cell for row in rows for cell in row],
        "Supplementary Table S3. Known gene function of top clones",
    ]


def test_parse_table_s2_reads_four_cell_rows(tmp_path: Path) -> None:
    rows = [
        ("Sg581", "RFC4", "Activation", "tctcatcattggacatgttgttt"),
        ("Sg635", "RPS18B", "Activation", "ctggggccatccaagctcatcct"),
    ]
    path = _docx(tmp_path / "s2.docx", _table_s2_paragraphs(rows))
    assert m.parse_table_s2(path) == rows


def test_audit_table_s2_refuses_a_table_that_lost_the_snz3_guides(
    tmp_path: Path,
) -> None:
    rows = [
        ("Sg581", "RFC4", "Activation", "tctcatcattggacatgttgttt"),
        ("Sg635", "RPS18B", "Activation", "ctggggccatccaagctcatcct"),
        ("Sg491", m.SNZ3_TABLE_S2_TARGET, "Activation", "caataaagtgacgcgccgcccaa"),
    ]
    path = _docx(tmp_path / "s2.docx", _table_s2_paragraphs(rows))
    with pytest.raises(RuntimeError, match="Activation guides for"):
        m.audit_table_s2(path)


def test_audit_table_s2_refuses_a_changed_spacer(tmp_path: Path) -> None:
    rows = [
        ("Sg581", "RFC4", "Activation", "aaaaaaaaaaaaaaaaaaaaaaa"),
        ("Sg635", "RPS18B", "Activation", "ctggggccatccaagctcatcct"),
        ("Sg491", m.SNZ3_TABLE_S2_TARGET, "Activation", "caataaagtgacgcgccgcccaa"),
        ("Sg492", m.SNZ3_TABLE_S2_TARGET, "Activation", "Same as Sg491"),
    ]
    path = _docx(tmp_path / "s2.docx", _table_s2_paragraphs(rows))
    with pytest.raises(RuntimeError, match="exactly one Activation guide"):
        m.audit_table_s2(path)


def test_parse_table_s2_refuses_a_document_without_the_table_s3_delimiter(
    tmp_path: Path,
) -> None:
    rows = [("Sg581", "RFC4", "Activation", "tctcatcattggacatgttgttt")]
    paragraphs = _table_s2_paragraphs(rows)[:-1]
    path = _docx(tmp_path / "s2.docx", paragraphs)
    with pytest.raises(RuntimeError, match="not delimited as expected in si1.docx"):
        m.parse_table_s2(path)


def test_parse_table_s2_refuses_a_partial_row(tmp_path: Path) -> None:
    paragraphs = _table_s2_paragraphs(
        [("Sg581", "RFC4", "Activation", "tctcatcattggacatgttgttt")]
    )
    paragraphs.insert(-1, "Sg635")
    path = _docx(tmp_path / "s2.docx", paragraphs)
    with pytest.raises(RuntimeError, match="Table S2 holds 5 cells, not a whole"):
        m.parse_table_s2(path)


# --------------------------------------------------------------------------- #
# The mirror manifest and the released sheets' shape
# --------------------------------------------------------------------------- #
def test_manifest_sha256_returns_the_recorded_pin_and_refuses_an_absent_path() -> None:
    manifest = Manifest(
        citation_key="dong2021",
        files=[
            ArtifactRecord(path=m.SI1_REL, role="raw_data", bytes=3, sha256="a" * 64),
            ArtifactRecord(path=m.SI2_REL, role="raw_data", bytes=5, sha256="b" * 64),
        ],
    )
    assert m.manifest_sha256(manifest, m.SI2_REL) == "b" * 64
    assert m.manifest_sha256(manifest, m.SI1_REL) == "a" * 64
    with pytest.raises(KeyError, match="si/absent.xlsx is not in the raw-mirror"):
        m.manifest_sha256(manifest, "si/absent.xlsx")


def _released_sheets(n_genes: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A counts sheet of ``n_genes`` rows and a totals sheet, both well formed."""
    counts = pd.DataFrame(
        {
            m.GENE_COLUMN: [f"Y{i:06d}" for i in range(n_genes)],
            m.LENGTH_COLUMN: [1000] * n_genes,
            **{column: [1] * n_genes for column in m.LIBRARY_COLUMNS},
        }
    )
    totals = pd.DataFrame(
        [[10] * len(m.LIBRARY_COLUMNS)],
        index=[m.MAPPED_READS_ROW],
        columns=m.LIBRARY_COLUMNS,
    )
    return counts, totals


def test_check_released_shape_accepts_the_pinned_rows_and_columns() -> None:
    counts, totals = _released_sheets(m.N_RELEASED_GENES)
    assert m.RnaseqDong2021Dataset._check_released_shape(counts, totals) is None


def test_check_released_shape_refuses_a_changed_gene_row_count() -> None:
    counts, totals = _released_sheets(m.N_RELEASED_GENES - 1)
    with pytest.raises(RuntimeError, match="'Read counts' holds 7126 gene rows, not"):
        m.RnaseqDong2021Dataset._check_released_shape(counts, totals)


def test_check_released_shape_refuses_a_missing_library_column() -> None:
    counts, totals = _released_sheets(m.N_RELEASED_GENES)
    with pytest.raises(
        RuntimeError, match=r"released library columns absent: \['R3-3'\]"
    ):
        m.RnaseqDong2021Dataset._check_released_shape(
            counts.drop(columns=["R3-3"]), totals
        )


def test_check_released_shape_refuses_a_repeated_geneid() -> None:
    counts, totals = _released_sheets(m.N_RELEASED_GENES)
    genes = [str(g) for g in counts[m.GENE_COLUMN]]
    counts[m.GENE_COLUMN] = [genes[0], *genes[1:-1], genes[0]]
    with pytest.raises(RuntimeError, match="'Read counts' repeats a Geneid"):
        m.RnaseqDong2021Dataset._check_released_shape(counts, totals)


def test_check_released_shape_refuses_totals_without_the_mapped_reads() -> None:
    counts, totals = _released_sheets(m.N_RELEASED_GENES)
    with pytest.raises(
        RuntimeError, match=r"'Total reads' lacks 'Mapped reads' for \['WT-2'\]"
    ):
        m.RnaseqDong2021Dataset._check_released_shape(
            counts, totals.drop(columns=["WT-2"])
        )
    with pytest.raises(
        RuntimeError, match="'Total reads' lacks 'Mapped reads' for all"
    ):
        m.RnaseqDong2021Dataset._check_released_shape(
            counts, totals.rename(index={m.MAPPED_READS_ROW: "Total reads"})
        )


# --------------------------------------------------------------------------- #
# Mirror-backed audits
# --------------------------------------------------------------------------- #
def test_the_released_table_s2_still_says_what_the_guides_claim() -> None:
    path = _mirror_file(m.SI1_REL)
    if path is None:
        pytest.skip("Dong 2021 raw mirror not mounted")
    m.audit_table_s2(path)
    rows = m.parse_table_s2(path)
    assert len(rows) == 24
    snz3 = [r for r in rows if r[1] == m.SNZ3_TABLE_S2_TARGET]
    assert len(snz3) == 7


def test_every_sourced_value_is_backed_by_its_verbatim_quote() -> None:
    if _LIBRARY is None or not _LIBRARY.is_dir():
        pytest.skip("torchcell-library mirror not mounted")
    values = [value for value in vars(m).values() if isinstance(value, SourcedValue)]
    assert len(values) >= 12
    for value in values:
        result = audit_sourced_value(value, _LIBRARY)
        assert result.passed, f"{value.value!r}: {result.message}"


# --------------------------------------------------------------------------- #
# The real build
# --------------------------------------------------------------------------- #
@pytest.fixture
def built(tmp_path: Path) -> m.RnaseqDong2021Dataset:
    """The dataset built from the pinned mirror files copied into a fresh root."""
    si1 = _mirror_file(m.SI1_REL)
    si2 = _mirror_file(m.SI2_REL)
    if si1 is None or si2 is None:
        pytest.skip("Dong 2021 raw mirror not mounted")
    root = tmp_path / "rnaseq_dong2021"
    (root / "raw").mkdir(parents=True)
    shutil.copyfile(si1, root / "raw" / m.SI1_FILENAME)
    shutil.copyfile(si2, root / "raw" / m.SI2_FILENAME)
    return m.RnaseqDong2021Dataset(root=str(root))


@pytest.mark.data
def test_the_release_builds_twelve_records_of_all_7127_released_rows(
    built: m.RnaseqDong2021Dataset,
) -> None:
    """12 libraries x 7,127 gene rows = 85,524 stored values, the whole released matrix.

    Nothing is dropped: the stored counts of each library sum EXACTLY to that library's
    released 'Mapped reads' cell, zero counts included, the 421 non-ORF rows included.
    """
    assert len(built) == 12
    labels = [built[i]["experiment"]["phenotype"]["replicate_id"] for i in range(12)]
    assert labels == m.LIBRARY_COLUMNS
    total_values = 0
    for i in range(12):
        phenotype = built[i]["experiment"]["phenotype"]
        counts = phenotype["expression_count"]
        assert len(counts) == 7127
        assert len(phenotype["expression_tpm"]) == 7127
        assert sum(counts.values()) == phenotype["n_mapped_reads"]
        assert sum(phenotype["expression_tpm"].values()) == pytest.approx(1e6)
        total_values += len(counts)
    assert total_values == 85_524


@pytest.mark.data
def test_named_records_carry_the_released_values(
    built: m.RnaseqDong2021Dataset,
) -> None:
    """WT-1, R1-1 and R3-3 against the released cells of the 'Read counts' sheet, and
    the 'Total reads' sheet's mapped-read totals.
    """
    wt1 = built[0]["experiment"]["phenotype"]
    assert wt1["replicate_id"] == "WT-1"
    assert wt1["n_mapped_reads"] == 42_007_653
    assert wt1["expression_count"]["YDL248W"] == 4446
    assert wt1["expression_tpm"]["YDL248W"] == pytest.approx(91.59718981235822)
    r1 = built[3]["experiment"]
    assert r1["phenotype"]["replicate_id"] == "R1-1"
    assert r1["phenotype"]["n_mapped_reads"] == 37_295_784
    assert r1["phenotype"]["expression_count"]["YDL248W"] == 3841
    assert r1["phenotype"]["expression_count"]["snR63"] == 133
    assert r1["phenotype"]["expression_tpm"]["YDL248W"] == pytest.approx(
        89.87342052981072
    )
    r3 = built[11]["experiment"]
    assert r3["phenotype"]["replicate_id"] == "R3-3"
    assert r3["phenotype"]["n_mapped_reads"] == 33_377_433
    assert r3["phenotype"]["expression_count"]["YDR133C"] == 26955
    assert r3["phenotype"]["expression_tpm"]["YDR133C"] == pytest.approx(
        2428.580650666024
    )


@pytest.mark.data
def test_the_built_genotypes_accumulate_and_the_reference_is_the_wt_mean(
    built: m.RnaseqDong2021Dataset,
) -> None:
    sizes = [
        len(built[i]["experiment"]["genotype"]["perturbations"]) for i in range(12)
    ]
    assert sizes == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    names = {
        p["systematic_gene_name"]
        for p in built[11]["experiment"]["genotype"]["perturbations"]
    }
    assert names == {"SNZ3", "RFC4", "RPS18B"}
    reference = built[0]["reference"]["phenotype_reference"]
    assert reference["replicate_id"] is None
    assert reference["n_mapped_reads"] is None
    assert [g["field"] for g in reference["provenance_gaps"]] == ["n_mapped_reads"]
    assert reference["expression_count"]["YDL248W"] == 4206
    assert reference["expression_tpm"]["YDL248W"] == pytest.approx(91.29185420219953)
    assert built[0]["reference"]["genome_reference"]["strain"] == "bAID6-SAM-VP16"


@pytest.mark.data
def test_the_build_records_that_no_rule_dropped_a_record(
    built: m.RnaseqDong2021Dataset,
) -> None:
    import json

    log = json.loads(
        Path(osp.join(built.preprocess_dir, "dropped_records.json")).read_text()
    )
    assert log["source_records"] == 12
    assert log["kept_records"] == 12
    assert log["dropped_records"] == 0
    assert log["rules"][0]["rule"] == "none"
