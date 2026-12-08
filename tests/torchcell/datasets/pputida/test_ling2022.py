# tests/torchcell/datasets/pputida/test_ling2022.py
# [[tests.torchcell.datasets.pputida.test_ling2022]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/pputida/test_ling2022.py
"""The Ling 2022 P. putida muconate titer loader.

Two tiers. The always-run tests exercise every record builder (genotype, the two
media, the two environments, the per-replicate and reference phenotypes) with the
typed gaps this paper forces, and the two Source Data readers over synthetic
workbooks whose cells are placed exactly where the real parser looks -- so the
71-record arithmetic, the sheet-block scoping and every refusal are pinned rather
than remembered.

The ``@requires_mirror`` tests read the real ``$DATA_ROOT`` raw mirror: they hash the
two consumed workbooks against the pinned constants, re-read every embedded quote out
of the pinned ``paper.md``, parse the real Source Data into its 66 shake-flask + 5
bioreactor records with the exact figure-printed values pinned, and build the LMDB end
to end, reading it back through the verification runner. They are skipped when the
mirror or the OCR is not present.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd
import pytest

import torchcell.datasets.pputida.ling2022 as m
from torchcell.data import Organism
from torchcell.datamodels.schema import (
    ConcentrationUnit,
    HeterologousPathwayPerturbation,
    ProductivityUnit,
    ProductTiterExperiment,
    ProductYieldUnit,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SampleUnit,
)

DATA_ROOT = os.environ.get("DATA_ROOT", "")
_MIRROR = Path(DATA_ROOT, "torchcell-raw", m.CITATION_KEY) if DATA_ROOT else None
_LIBRARY = Path(DATA_ROOT, "torchcell-library", m.CITATION_KEY) if DATA_ROOT else None

requires_mirror = pytest.mark.skipif(
    _MIRROR is None or not (_MIRROR / m.SOURCE_DATA_REL).exists(),
    reason="the Ling 2022 raw mirror is not deposited under $DATA_ROOT",
)
requires_library = pytest.mark.skipif(
    _LIBRARY is None or not (_LIBRARY / m.PAPER_MD).exists(),
    reason="the Ling 2022 OCR mirror is not present under $DATA_ROOT",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- #
# Record arithmetic and organism
# --------------------------------------------------------------------------- #
def test_the_record_count_is_the_blocks_times_three_plus_five_reactors() -> None:
    """22 shake-flask blocks x 3 replicates + 5 bioreactor records = 71."""
    assert len(m.SHAKE_FLASK_BLOCKS) == 22
    assert m.EXPECTED_RECORDS == 22 * 3 + 5 == 71


def test_the_released_count_is_the_stored_records_plus_the_held_out_isolates() -> None:
    """71 stored titers + 12 Suppl Fig 3 + 15 Suppl Fig 4 held out = 98 released."""
    assert dict((src, n) for src, n, _ in m.HELD_OUT) == {
        "Suppl. Figure 3": 12,
        "Suppl. Figure 4": 15,
    }
    assert m.RECORDS_RELEASED == m.EXPECTED_RECORDS + 12 + 15 == 98


def test_the_dataset_declares_the_putida_organism() -> None:
    """The class pins its organism, as the registry and the candidate gate require."""
    assert m.MuconateTiterLing2022Dataset.organism == Organism.pputida


def test_the_raw_file_names_are_the_two_consumed_workbooks() -> None:
    """The genotype table and the Source Data workbook, and nothing else."""
    assert set(m.MuconateTiterLing2022Dataset.raw_file_names.fget(None)) == {  # type: ignore[attr-defined]
        m.SI_STRAINS_FILENAME,
        m.SOURCE_DATA_FILENAME,
    }


# --------------------------------------------------------------------------- #
# Genotype -- released identifiers, no annotation resolution
# --------------------------------------------------------------------------- #
def test_the_base_strain_carries_the_chassis_deletions_and_additions_only() -> None:
    """QP328 has nine deletions and the fifteen shared additions, no ALE edits."""
    g = m.strain_genotype("QP328")
    assert len(g.perturbations) == 24
    deletions = [
        p for p in g.perturbations if isinstance(p, ReleasedIdentifierPerturbation)
    ]
    assert len(deletions) == 9
    assert all(d.released_kind == ReleasedKind.deletion for d in deletions)
    assert {d.perturbed_gene_name for d in deletions} == set(m._CHASSIS_DELETIONS)
    # pgi-1 is restored, so it is never stored as a deletion.
    assert "pgi-1" not in {d.perturbed_gene_name for d in deletions}


def test_every_deletion_keeps_the_released_namespace_and_is_not_resolved() -> None:
    """The genome never gates: identifiers are stored verbatim in the KT2440 namespace."""
    g = m.strain_genotype("QP328")
    for p in g.perturbations:
        assert p.gene_namespace == m.KT2440_NAMESPACE


def test_the_evolved_strain_adds_the_promoter_allele_and_the_duplication() -> None:
    """QP478 adds the PP_2569 promoter G->A and the PP_5050-PP_5242 duplication."""
    g = m.strain_genotype("QP478")
    released = {
        (p.perturbed_gene_name, p.released_kind)
        for p in g.perturbations
        if isinstance(p, ReleasedIdentifierPerturbation)
    }
    assert ("PP_2569", ReleasedKind.sequence_allele) in released
    assert ("PP_5050", ReleasedKind.sequence_allele) in released
    assert len(g.perturbations) == 26


def test_the_xyle_point_mutations_are_the_heterologous_copys_variant() -> None:
    """The ALE xylE substitutions ride on the E. coli xylE addition, per strain."""
    for strain, expected in (
        ("QP328", None),
        ("QP478", "A62V, A455V"),
        ("LC078", "A62V"),
        ("LC093", "A455V"),
    ):
        g = m.strain_genotype(strain)
        xyle = [
            p
            for p in g.perturbations
            if isinstance(p, HeterologousPathwayPerturbation)
            and p.perturbed_gene_name == "xylE"
        ]
        assert len(xyle) == 1
        assert xyle[0].variant == expected
        assert xyle[0].source_organism == "Escherichia coli"
        assert xyle[0].is_heterologous is True


def test_a_pykf_overexpression_strain_adds_one_addition_per_extra_copy() -> None:
    """LC168 adds aroK and aroB as native overexpressions at pykF."""
    g = m.strain_genotype("LC168")
    assert len(g.perturbations) == 27
    pykf = [
        p
        for p in g.perturbations
        if isinstance(p, HeterologousPathwayPerturbation)
        and p.integration_locus == "pykF"
    ]
    assert {p.perturbed_gene_name for p in pykf} == {"aroK", "aroB"}
    assert all(p.is_heterologous is False for p in pykf)


def test_every_addition_types_its_construct_placement_as_a_gap() -> None:
    """No per-strain construct contig is released; placement is a typed absence."""
    g = m.strain_genotype("LC224")
    additions = [
        p for p in g.perturbations if isinstance(p, HeterologousPathwayPerturbation)
    ]
    assert additions
    for p in additions:
        assert p.placement is None
        assert [gap.field for gap in p.provenance_gaps] == ["placement"]


def test_the_heterologous_pathway_genes_carry_their_source_organisms() -> None:
    """aroY/ecdB are E. cloacae, asbF is B. cereus, the xyl operon is E. coli."""
    g = m.strain_genotype("QP478")
    by_gene = {
        p.perturbed_gene_name: p
        for p in g.perturbations
        if isinstance(p, HeterologousPathwayPerturbation)
    }
    assert by_gene["aroY"].source_organism == "Enterobacter cloacae"
    assert by_gene["asbF"].source_organism == "Bacillus cereus"
    assert by_gene["xylA"].source_organism == "Escherichia coli"
    # catA and the restored pgi-1 are native, not heterologous.
    assert by_gene["catA"].is_heterologous is False
    assert by_gene["pgi-1"].is_heterologous is False


# --------------------------------------------------------------------------- #
# Media and environment
# --------------------------------------------------------------------------- #
def test_the_two_media_are_synthetic_m9_with_every_component_sourced() -> None:
    """Each modified-M9 recipe is synthetic and every component carries a quote."""
    for media in (m.shake_flask_media(), m.bioreactor_media()):
        assert media.is_synthetic is True
        assert media.base_medium == "M9"
        assert media.components
        for comp in media.components:
            assert comp.provenance
            assert comp.provenance[0].quote


def test_each_carbon_condition_carries_one_factor_per_sugar() -> None:
    """XYL is one sugar, the glucose+xylose mixture is two."""
    assert len(m.shake_flask_environment("XYL").perturbations) == 1
    assert len(m.shake_flask_environment("GLU").perturbations) == 1
    gx = m.shake_flask_environment("GX")
    assert len(gx.perturbations) == 2


def test_the_shake_flask_environment_gaps_the_two_values_it_never_states() -> None:
    """Aerobicity and a fixed duration are typed gaps, not guesses."""
    env = m.shake_flask_environment("XYL")
    assert env.aerobicity is None
    assert env.duration_hours is None
    assert {g.field for g in env.provenance_gaps} == {"aerobicity", "duration_hours"}
    assert env.temperature is not None
    assert env.temperature.value == m.TEMPERATURE_C


def test_the_bioreactor_environment_states_its_aerobicity_and_duration() -> None:
    """The bioreactor is sparged with air for a stated number of hours."""
    env = m.bioreactor_environment(96.6)
    assert env.aerobicity == "aerobic"
    assert env.duration_hours == 96.6
    assert len(env.perturbations) == 2


# --------------------------------------------------------------------------- #
# Phenotype -- typed gaps
# --------------------------------------------------------------------------- #
def test_a_shake_flask_replicate_is_a_single_measurement_with_no_productivity() -> None:
    """One biological replicate: uncertainty and productivity are typed gaps."""
    ph = m.titer_phenotype(
        titer=10.0,
        titer_unit=ConcentrationUnit.millimolar,
        product_yield=0.3,
        replicate_id="Sample 1",
        productivity=None,
    )
    assert ph.n_samples == 1
    assert ph.sample_unit == SampleUnit.biological_replicate
    assert ph.productivity is None
    assert ph.product_yield_unit == ProductYieldUnit.mol_per_mol_substrate
    fields = {g.field for g in ph.provenance_gaps}
    assert {
        "titer_uncertainty",
        "titer_uncertainty_type",
        "productivity",
        "productivity_unit",
    } <= fields


def test_a_bioreactor_record_carries_productivity_and_no_productivity_gap() -> None:
    """When productivity is released it is stored, with its g/L/h unit and no gap."""
    ph = m.titer_phenotype(
        titer=33.7,
        titer_unit=ConcentrationUnit.g_per_l,
        product_yield=0.51,
        replicate_id="R1",
        productivity=0.18,
    )
    assert ph.productivity == 0.18
    assert ph.productivity_unit == ProductivityUnit.g_per_l_per_h
    assert "productivity" not in {g.field for g in ph.provenance_gaps}


def test_the_reference_titer_is_a_typed_absence() -> None:
    """No unperturbed KT2440 control titer is released; the reference gaps it."""
    ref = m.reference_phenotype()
    assert ref.titer is None
    assert [g.field for g in ref.provenance_gaps] == ["titer"]


def test_the_product_is_resolved_cis_cis_muconate() -> None:
    """The product joins the shared cis,cis-muconate compound entity."""
    assert "muconate" in m.muconate().name.lower()


# --------------------------------------------------------------------------- #
# Source Data parsing over synthetic workbooks
# --------------------------------------------------------------------------- #
def _write_shake_sheet(ws: Any, title: str, samples: list[tuple[float, float]]) -> None:
    """Place a title in A1 and Sample N rows with titer in B and yield in D."""
    ws["A1"] = title
    r = 3
    for i, (titer, fraction) in enumerate(samples, start=1):
        ws[f"A{r}"] = f"Sample {i}"
        ws[f"B{r}"] = titer
        ws[f"D{r}"] = fraction
        r += 1


def test_a_shake_flask_block_reads_three_samples_from_b_and_d(tmp_path: Path) -> None:
    """The reader returns one record per Sample row, titer from B, yield from D."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Figure 1c"
    _write_shake_sheet(ws, "Figure 1c", [(8.55, 0.247), (8.72, 0.254), (9.01, 0.266)])
    path = tmp_path / "s.xlsx"
    wb.save(path)
    block = m.ShakeFlaskBlock(
        sheet="Figure 1c", block_title="Figure 1c", strain="QP328", condition="GX"
    )
    wb2 = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        rows = m._read_shake_flask(wb2, block)
    finally:
        wb2.close()
    assert len(rows) == 3
    assert rows[0].titer == 8.55
    assert rows[0].product_yield == 0.247
    assert rows[0].titer_unit == ConcentrationUnit.millimolar
    assert rows[0].format == "shake_flask"
    assert rows[0].productivity is None


def test_only_the_named_sub_block_is_read_from_a_multi_block_sheet(
    tmp_path: Path,
) -> None:
    """A sheet with two labelled sub-blocks yields only the requested one."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Figure 2c"
    ws["A1"] = "Figure 2c_LC091"
    ws["A2"] = "Sample 1"
    ws["B2"] = 1.0
    ws["D2"] = 0.1
    ws["A3"] = "Sample 2"
    ws["B3"] = 2.0
    ws["D3"] = 0.2
    ws["A4"] = "Sample 3"
    ws["B4"] = 3.0
    ws["D4"] = 0.3
    ws["A6"] = "Figure 2c_QP478"
    ws["A7"] = "Sample 1"
    ws["B7"] = 9.0
    ws["D7"] = 0.9
    path = tmp_path / "s.xlsx"
    wb.save(path)
    wb2 = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        rows = m._read_shake_flask(
            wb2,
            m.ShakeFlaskBlock(
                sheet="Figure 2c",
                block_title="Figure 2c_LC091",
                strain="LC091",
                condition="XYL",
            ),
        )
    finally:
        wb2.close()
    assert [r.titer for r in rows] == [1.0, 2.0, 3.0]


def test_a_block_with_the_wrong_sample_count_is_refused(tmp_path: Path) -> None:
    """A block that does not carry three samples is an error, not a silent short read."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Figure 1c"
    _write_shake_sheet(ws, "Figure 1c", [(8.55, 0.247), (8.72, 0.254)])
    path = tmp_path / "s.xlsx"
    wb.save(path)
    wb2 = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        with pytest.raises(RuntimeError, match="expected 3"):
            m._read_shake_flask(
                wb2,
                m.ShakeFlaskBlock(
                    sheet="Figure 1c",
                    block_title="Figure 1c",
                    strain="QP328",
                    condition="GX",
                ),
            )
    finally:
        wb2.close()


def test_a_non_numeric_titer_cell_is_refused(tmp_path: Path) -> None:
    """A text value where a number is expected stops the read."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Figure 1c"
    ws["A1"] = "Figure 1c"
    ws["A3"] = "Sample 1"
    ws["B3"] = "n/a"
    ws["D3"] = 0.2
    path = tmp_path / "s.xlsx"
    wb.save(path)
    wb2 = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        with pytest.raises(RuntimeError, match="non-numeric"):
            m._read_shake_flask(
                wb2,
                m.ShakeFlaskBlock(
                    sheet="Figure 1c",
                    block_title="Figure 1c",
                    strain="QP328",
                    condition="GX",
                ),
            )
    finally:
        wb2.close()


def _write_bioreactor_sheet(
    ws: Any, final_row: dict[str, float | str], hours: float
) -> None:
    """A time column in A with one final numeric time, and the reactor columns."""
    ws["A1"] = "Hours"
    ws["A2"] = 0.0
    ws["A3"] = hours
    for col, value in final_row.items():
        ws[f"{col}3"] = value


def test_a_two_reactor_block_reads_both_reactors_in_g_per_l(tmp_path: Path) -> None:
    """Columns B/C titer, J/K yield percent, N/O productivity, at the final time."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Figure 5a"
    _write_bioreactor_sheet(
        ws, {"B": 8.95, "C": 9.70, "J": 26.1, "K": 25.7, "N": 0.093, "O": 0.100}, 96.6
    )
    path = tmp_path / "b.xlsx"
    wb.save(path)
    wb2 = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        rows = m._read_bioreactor(
            wb2,
            m.BioreactorBlock(
                sheet="Figure 5a", strain="QP478", duration_hours=96.6, reactors=2
            ),
        )
    finally:
        wb2.close()
    assert len(rows) == 2
    assert rows[0].replicate_id == "R1"
    assert rows[0].titer == 8.95
    assert rows[0].titer_unit == ConcentrationUnit.g_per_l
    assert abs(rows[0].product_yield - 0.261) < 1e-9
    assert rows[0].productivity == 0.093
    assert rows[1].replicate_id == "R2"


def test_a_single_reactor_block_reads_one_record(tmp_path: Path) -> None:
    """Figure 5c is a singlet: titer B, yield F percent, productivity H."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Figure 5c"
    _write_bioreactor_sheet(ws, {"B": 33.7, "F": 51.0, "H": 0.18}, 191.0)
    path = tmp_path / "b.xlsx"
    wb.save(path)
    wb2 = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        rows = m._read_bioreactor(
            wb2,
            m.BioreactorBlock(
                sheet="Figure 5c", strain="LC224", duration_hours=191.0, reactors=1
            ),
        )
    finally:
        wb2.close()
    assert len(rows) == 1
    assert rows[0].titer == 33.7
    assert abs(rows[0].product_yield - 0.51) < 1e-9
    assert rows[0].productivity == 0.18


def test_a_bioreactor_final_time_that_disagrees_is_refused(tmp_path: Path) -> None:
    """The block's expected duration must equal the final numeric time row."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Figure 5a"
    _write_bioreactor_sheet(
        ws, {"B": 8.95, "C": 9.70, "J": 26.1, "K": 25.7, "N": 0.09, "O": 0.10}, 72.0
    )
    path = tmp_path / "b.xlsx"
    wb.save(path)
    wb2 = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        with pytest.raises(RuntimeError, match="final time"):
            m._read_bioreactor(
                wb2,
                m.BioreactorBlock(
                    sheet="Figure 5a", strain="QP478", duration_hours=96.6, reactors=2
                ),
            )
    finally:
        wb2.close()


# --------------------------------------------------------------------------- #
# The real mirror
# --------------------------------------------------------------------------- #
@requires_mirror
def test_both_consumed_workbooks_hash_to_the_pinned_constants() -> None:
    """The two Source files this loader reads are pinned by sha256."""
    assert _MIRROR is not None
    assert _sha256(_MIRROR / m.SI_STRAINS_REL) == m.SI_STRAINS_SHA256
    assert _sha256(_MIRROR / m.SOURCE_DATA_REL) == m.SOURCE_DATA_SHA256


@requires_mirror
def test_the_manifest_records_the_source_data_digest_the_module_pins() -> None:
    """The raw-mirror manifest and the module constant agree on the Source Data file."""
    manifest = m.load_manifest()
    assert m.manifest_sha256(manifest, m.SOURCE_DATA_REL) == m.SOURCE_DATA_SHA256
    with pytest.raises(KeyError):
        m.manifest_sha256(manifest, "si/does-not-exist.xlsx")


@requires_library
def test_every_embedded_quote_is_verbatim_in_the_pinned_paper_md() -> None:
    """All eight environment quotes re-read, after the OCR hash is checked."""
    assert m.verify_quotes() == 8


@requires_mirror
def test_the_real_source_data_parses_into_sixty_six_plus_five_records() -> None:
    """The real workbook yields 66 shake-flask and 5 bioreactor records."""
    assert _MIRROR is not None
    rows = m.read_titer_rows(str(_MIRROR / m.SOURCE_DATA_REL))
    assert len(rows) == m.EXPECTED_RECORDS
    shake = [r for r in rows if r.format == "shake_flask"]
    bio = [r for r in rows if r.format == "bioreactor"]
    assert len(shake) == 66
    assert len(bio) == 5
    # Figure 5c is the single 191 h LC224 reactor at 33.7 g/L.
    fig5c = [r for r in bio if r.source.startswith("Figure 5c")]
    assert len(fig5c) == 1
    assert fig5c[0].titer == 33.7
    assert fig5c[0].productivity == 0.18
    assert fig5c[0].strain == "LC224"


@requires_mirror
@requires_library
def test_the_real_build_holds_one_record_per_released_replicate(tmp_path: Path) -> None:
    """Build the store from the real mirror and read back 71 valid experiments."""
    from torchcell.verification.runners import load_records

    root = str(tmp_path / "muconate_titer_ling2022")
    m.MuconateTiterLing2022Dataset(root=root)
    records = load_records(root)
    assert len(records) == m.EXPECTED_RECORDS
    products = set()
    for record in records:
        ProductTiterExperiment.model_validate(record["experiment"])
        products.add(record["experiment"]["phenotype"]["product"]["name"])
    assert len(products) == 1  # every record is the one muconate compound
    # The ledger and the held-out note are both written.
    assert (
        tmp_path / "muconate_titer_ling2022" / "preprocess" / "titer_rows.csv"
    ).exists()
    assert (
        tmp_path / "muconate_titer_ling2022" / "preprocess" / "held_out.csv"
    ).exists()


# --------------------------------------------------------------------------- #
# Verification (L0 to L4) on a synthetic store, no mirror needed
# --------------------------------------------------------------------------- #
def _synthetic_rows() -> list[m.TiterRow]:
    """Eleven shake-flask rows and one reactor, so byte order differs from row order."""
    rows = [
        m.TiterRow(
            source="Figure 1c",
            strain="QP328",
            condition="GX",
            format="shake_flask",
            titer=1.5 + i / 7,
            titer_unit=ConcentrationUnit.millimolar,
            product_yield=0.1 + i / 300,
            productivity=None,
            duration_hours=None,
            replicate_id=f"Sample {i + 1}",
        )
        for i in range(11)
    ]
    rows.append(
        m.TiterRow(
            source="Figure 5c",
            strain="LC224",
            condition="bioreactor",
            format="bioreactor",
            titer=33.7,
            titer_unit=ConcentrationUnit.g_per_l,
            product_yield=0.46,
            productivity=0.18,
            duration_hours=191.0,
            replicate_id="Reactor 1",
        )
    )
    return rows


def _synthetic_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows: list[m.TiterRow]
) -> str:
    """A ledger on disk plus patched record and mirror readers; returns the root."""
    from torchcell.verification import runners

    records_by_key = {}
    for i, row in enumerate(rows):
        environment = (
            m.shake_flask_environment(row.condition)
            if row.duration_hours is None
            else m.bioreactor_environment(row.duration_hours)
        )
        experiment = ProductTiterExperiment(
            dataset_name="muconate_titer_ling2022",
            genotype=m.strain_genotype(row.strain),
            environment=environment,
            phenotype=m.titer_phenotype(
                titer=row.titer,
                titer_unit=row.titer_unit,
                product_yield=row.product_yield,
                replicate_id=row.replicate_id,
                productivity=row.productivity,
            ),
        )
        records_by_key[str(i).encode()] = {
            "experiment": experiment.model_dump(mode="json")
        }
    records = [records_by_key[key] for key in sorted(records_by_key)]
    root = tmp_path / "muconate_titer_ling2022"
    (root / "preprocess").mkdir(parents=True)
    pd.DataFrame([row.model_dump() for row in rows]).to_csv(
        root / "preprocess" / "titer_rows.csv", index=False
    )
    monkeypatch.setattr(runners, "load_records", lambda _root: records)
    monkeypatch.setattr(m, "load_manifest", lambda _data_root=None: None)
    monkeypatch.setattr(
        m, "manifest_sha256", lambda _manifest, _relpath: m.SOURCE_DATA_SHA256
    )
    monkeypatch.setattr(m, "read_titer_rows", lambda _path: list(rows))
    monkeypatch.setattr(m, "EXPECTED_RECORDS", len(rows))
    return str(root)


def test_verify_build_passes_every_level_and_joins_by_row_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The store iterates in byte-key order; the join still pairs each row with itself."""
    rows = _synthetic_rows()
    root = _synthetic_store(tmp_path, monkeypatch, rows)
    report = m.verify_build(root, str(tmp_path))
    assert report.passed
    assert report.dataset_name == "MuconateTiterLing2022Dataset"
    assert report.provenance is not None
    assert report.provenance.sha256 == m.SOURCE_DATA_SHA256
    assert [(r.level, r.name) for r in report.results] == [
        (0, "structural"),
        (1, "count"),
        (2, "value_fidelity"),
        (2, "cross_method"),
        (3, "every_titer_is_on_the_unit_its_block_released"),
        (3, "every_record_is_one_replicate_with_typed_absent_uncertainty"),
        (3, "productivity_is_stored_exactly_where_the_release_carries_one"),
        (2, "cross_method"),
        (4, "cross_source"),
    ]


def test_verify_build_fails_l4_when_a_released_titer_differs_from_the_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One released cell that disagrees with its stored record fails the join."""
    rows = _synthetic_rows()
    root = _synthetic_store(tmp_path, monkeypatch, rows)
    changed = [rows[0].model_copy(update={"titer": rows[0].titer + 1.0}), *rows[1:]]
    monkeypatch.setattr(m, "read_titer_rows", lambda _path: changed)
    report = m.verify_build(root, str(tmp_path))
    assert not report.passed
    failed = [(r.level, r.name) for r in report.results if not r.passed]
    assert failed == [(4, "cross_source")]


# --------------------------------------------------------------------------- #
# Mirror plumbing over a synthetic mirror (no $DATA_ROOT needed)
# --------------------------------------------------------------------------- #
def _synthetic_mirror(root: Path, files: dict[str, bytes]) -> None:
    """A raw mirror under ``root`` holding ``files`` plus a manifest recording them."""
    raw = root / m.RAW_DIR_REL
    records = []
    for rel, payload in files.items():
        path = raw / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        records.append(
            {
                "path": rel,
                "role": "supplement",
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    manifest = {"citation_key": m.CITATION_KEY, "files": records}
    import json

    (raw / "manifest.json").write_text(json.dumps(manifest))


def test_mirror_directories_hang_off_the_data_root(tmp_path: Path) -> None:
    """The raw and library mirrors are the citation key under the data root."""
    assert m.raw_mirror_dir(str(tmp_path)) == tmp_path / m.RAW_DIR_REL
    assert m.library_mirror_dir(str(tmp_path)) == tmp_path / m.LIBRARY_DIR_REL


def test_the_data_root_comes_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With no argument the mirror directory reads ``$DATA_ROOT``."""
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    assert m._data_root() == str(tmp_path)
    assert m.raw_mirror_dir() == tmp_path / m.RAW_DIR_REL


def test_the_manifest_sha256_is_looked_up_by_relpath(tmp_path: Path) -> None:
    """A recorded file returns its sha256; an unrecorded one is a KeyError."""
    _synthetic_mirror(tmp_path, {"a.bin": b"alpha"})
    manifest = m.load_manifest(str(tmp_path))
    assert m.manifest_sha256(manifest, "a.bin") == hashlib.sha256(b"alpha").hexdigest()
    with pytest.raises(KeyError, match="b.bin"):
        m.manifest_sha256(manifest, "b.bin")


def test_linking_a_mirror_file_symlinks_it_after_the_pin_check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A pinned file is linked into raw/; a manifest that disagrees is refused."""
    payload = b"workbook"
    digest = hashlib.sha256(payload).hexdigest()
    _synthetic_mirror(tmp_path, {"si/x.bin": payload})
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    raw_dir = str(tmp_path / "raw")
    pin = m.RawFile(relpath="si/x.bin", filename="x.bin", sha256=digest)
    m._link_mirror_files(raw_dir, [pin])
    assert (tmp_path / "raw" / "x.bin").read_bytes() == payload
    wrong = m.RawFile(relpath="si/x.bin", filename="y.bin", sha256="0" * 64)
    with pytest.raises(Exception, match="x.bin"):
        m._link_mirror_files(raw_dir, [wrong])


def test_a_pinned_file_missing_from_the_mirror_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A manifest entry whose file is gone raises rather than linking nothing."""
    payload = b"gone"
    _synthetic_mirror(tmp_path, {"si/x.bin": payload})
    (tmp_path / m.RAW_DIR_REL / "si" / "x.bin").unlink()
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    pin = m.RawFile(
        relpath="si/x.bin", filename="x.bin", sha256=hashlib.sha256(payload).hexdigest()
    )
    with pytest.raises(RuntimeError, match="missing from mirror"):
        m._link_mirror_files(str(tmp_path / "raw"), [pin])


def _synthetic_paper(root: Path, text: str) -> str:
    """Write a paper.md under the library mirror; return its sha256."""
    path = root / m.LIBRARY_DIR_REL / m.PAPER_MD
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_verify_quotes_counts_quotes_verbatim_in_the_pinned_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Every embedded quote present in the pinned OCR is counted."""
    quotes = ("alpha beta", "gamma")
    digest = _synthetic_paper(tmp_path, "x alpha beta y gamma z")
    monkeypatch.setattr(m, "PAPER_MD_SHA256", digest)
    monkeypatch.setattr(m, "_PAPER_QUOTES", quotes)
    assert m.verify_quotes(str(tmp_path)) == 2


def test_verify_quotes_refuses_a_moved_ocr_and_a_missing_quote(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An OCR whose hash moved, or one lacking a quote, is refused."""
    digest = _synthetic_paper(tmp_path, "only alpha here")
    monkeypatch.setattr(m, "_PAPER_QUOTES", ("alpha", "absent quote"))
    with pytest.raises(RuntimeError, match="the OCR mirror moved"):
        m.verify_quotes(str(tmp_path))
    monkeypatch.setattr(m, "PAPER_MD_SHA256", digest)
    with pytest.raises(RuntimeError, match="1 of 2 quotes are not verbatim"):
        m.verify_quotes(str(tmp_path))


def test_the_publication_is_this_paper_by_doi() -> None:
    """The publication record carries the DOI and its resolver URL."""
    pub = m.publication()
    assert pub.doi == m.DOI
    assert pub.doi_url == f"https://doi.org/{m.DOI}"


def test_a_bioreactor_cell_that_is_not_numeric_is_refused(tmp_path: Path) -> None:
    """A text cell in a reactor column stops the bioreactor read."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Figure 5c"
    _write_bioreactor_sheet(ws, {"B": 33.7, "F": "n/a", "H": 0.18}, 191.0)
    path = tmp_path / "b.xlsx"
    wb.save(path)
    wb2 = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        with pytest.raises(RuntimeError, match="non-numeric"):
            m._read_bioreactor(
                wb2,
                m.BioreactorBlock(
                    sheet="Figure 5c", strain="LC224", duration_hours=191.0, reactors=1
                ),
            )
    finally:
        wb2.close()


def test_a_sheet_with_no_numeric_time_row_is_refused(tmp_path: Path) -> None:
    """A bioreactor sheet whose column A holds no number has no final row."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Figure 5c"
    ws["A1"] = "Hours"
    path = tmp_path / "b.xlsx"
    wb.save(path)
    wb2 = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        with pytest.raises(RuntimeError, match="no numeric time row"):
            m._read_bioreactor(
                wb2,
                m.BioreactorBlock(
                    sheet="Figure 5c", strain="LC224", duration_hours=191.0, reactors=1
                ),
            )
    finally:
        wb2.close()
