# tests/torchcell/verification/test_segregant_perturbation_goldstein2025.py
# [[tests.torchcell.verification.test_segregant_perturbation_goldstein2025]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_segregant_perturbation_goldstein2025.py
"""The perturbation-on-segregant verifier on a synthetic Goldstein 2025 store.

The store is built by the real loader from the synthetic figshare deposit of
``test_goldstein2025`` with rows chosen so the released normalization is reproducible
(``raw_fitness`` = ``fitness`` + 0.1 in both tables). Released rows (geno_bc, guide_bc,
guide, fitness), in file order:

    R_ATC                          R_CON
    GA1 b1 gA  -0.30               GA1 b1 gA   0.10
    GA2 b2 gA  -0.28               GA1 b3 gB   0.06
    GB1 b4 gB  -0.10               GB1 b4 gB  -0.05
    GBY b5 gB   0.02               GBY b5 gB   0.00
    GB1 b6 c1  -0.04  control      GC1 b9 gA  -0.07
    GA1 b7 c2  -0.02  control      GB1 b6 c1  -0.04  control

Hand-derived values. 12 released rows, 9 records (4 + 5), 3 control lineages over 2
control gRNAs ledgered. The control gRNA in both tables is c1, raw mean 0.06 in each, so
1 control is retained and each median is 0.06; the R_CON raw mean is 0.1 (its fitness
sums to 0), so the R_CON-mean shift is 0.04 and both offsets are 0.06 + 0.04 = 0.1, the
released constant. Four backgrounds carry records (segA, segB, segC, x_BY_BYx; segC only
in R_CON). The guide table is the synthetic Hale 2024 Supplemental Data 3 (gA ->
YAL001C, gB -> YBL001C), read from that paper's raw mirror.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from tests.torchcell.datasets.scerevisiae import _hale2024_synthetic as syn
from tests.torchcell.datasets.scerevisiae import test_goldstein2025 as deposit
from torchcell.datasets.scerevisiae import goldstein2025 as g
from torchcell.datasets.scerevisiae import hale2024 as h
from torchcell.sequence.genome.registry import HALE2024_3S_VARIANTS, SGD_S288C_R64
from torchcell.verification import runners
from torchcell.verification import segregant_perturbation as sp
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
)
from torchcell.verification.runners import stream_records

ROWS: dict[str, list[tuple[str, str, str, float, float]]] = {
    "R_ATC": [
        ("GA1", "b1", "gA", -0.30, 0.050),
        ("GA2", "b2", "gA", -0.28, 0.051),
        ("GB1", "b4", "gB", -0.10, 0.052),
        ("GBY", "b5", "gB", 0.02, 0.053),
        ("GB1", "b6", "c1", -0.04, 0.054),
        ("GA1", "b7", "c2", -0.02, 0.055),
    ],
    "R_CON": [
        ("GA1", "b1", "gA", 0.10, 0.040),
        ("GA1", "b3", "gB", 0.06, 0.041),
        ("GB1", "b4", "gB", -0.05, 0.042),
        ("GBY", "b5", "gB", 0.00, 0.043),
        ("GC1", "b9", "gA", -0.07, 0.044),
        ("GB1", "b6", "c1", -0.04, 0.045),
    ],
}
_NAME = "crispri_segregant_goldstein2025"
_PROVENANCE = Provenance(source_uri="synthetic", citation_key=g.CITATION_KEY)
_SGD = {"YAL001C", "YBL001C", "YCL001W"}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> g.CrispriSegregantGoldstein2025Dataset:
    """Build the synthetic store and repoint the measured release counts at it."""
    deposit.write_deposit(tmp_path, monkeypatch, rows=ROWS)
    g.deposit_zip_members()
    dataset = g.CrispriSegregantGoldstein2025Dataset(
        root=str(tmp_path / "data/torchcell/crispri_segregant_goldstein2025"),
        genome=syn.StubGenome(),  # type: ignore[arg-type]
    )
    dataset.close_lmdb()
    monkeypatch.setattr(sp, "GOLDSTEIN_CONTROL_GUIDES_RELEASED", 2)
    monkeypatch.setattr(sp, "GOLDSTEIN_CONTROL_GUIDES_RETAINED", 1)
    monkeypatch.setattr(sp, "GOLDSTEIN_N_BACKGROUNDS", 4)
    hale_data = tmp_path / h.RAW_DIR_REL / "data"
    pins = {h.SD2: g.RAW_FILES[g.MATRIX].sha256, h.SD3: _sha(hale_data / h.SD3)}
    monkeypatch.setattr(
        h,
        "RELEASED_FILES",
        {
            name: spec.model_copy(update={"sha256": pins.get(name, spec.sha256)})
            for name, spec in h.RELEASED_FILES.items()
        },
    )
    return dataset


def _verify(
    dataset: g.CrispriSegregantGoldstein2025Dataset,
    tmp_path: Path,
    release: sp.Release | None = None,
) -> VerificationReport:
    genome = syn.StubGenome()
    genomes = tmp_path / "torchcell-genomes"
    s288c = genomes / SGD_S288C_R64 / h.S288C_ASSEMBLY_FSA
    variants = genomes / HALE2024_3S_VARIANTS / h.SD13
    return sp.verify_segregant_perturbation_streaming(
        stream_records(dataset.root),
        dataset_name=_NAME,
        provenance=_PROVENANCE,
        expected_count=9,
        raw_dir=dataset.raw_dir,
        preprocess_dir=dataset.preprocess_dir,
        s288c_fasta=s288c,
        variant_table=variants,
        parent_files={h.S288C_ASSEMBLY_FSA: s288c, h.SD13: variants},
        library_root=None,
        raw_root=None,
        resolve_gene_name=genome.resolve_gene_name,
        sgd_genes=_SGD,
        release=release or sp.goldstein_release(),
        guide_library=tmp_path / h.RAW_DIR_REL / "data" / h.SD3,
    )


def _by_name(report: VerificationReport) -> dict[str, Any]:
    return {r.name: r for r in report.results}


def test_the_goldstein_release_names_its_own_files_and_quotes() -> None:
    release = sp.goldstein_release()
    assert [a.screen_id for a in release.assays] == ["R_ATC", "R_CON"]
    assert release.control_screen == "R_CON"
    assert release.matrix_file == g.MATRIX
    assert (release.n_backgrounds, release.atc_dose_ug_per_ml) == (172, 0.25)
    assert (release.n_control_guides, release.n_control_guides_retained) == (85, 78)
    assert release.subset_matrix_file is None
    # the deposit's matrix is Hale 2024 Supplemental Data 2, byte for byte (both pins)
    assert release.shared_matrix_sha256 == g.RAW_FILES[g.MATRIX].sha256
    assert release.guide_library_sha256 == h.RELEASED_FILES[h.SD3].sha256
    # the four values deferred to Hale 2024 are audited where Hale 2024 sources them
    assert release.library_sourced == [
        *g.SOURCED_VALUES,
        h.EFFECTOR,
        h.BY_PARENT_TRANSFORMED,
        h.CROSS_PARENTS,
    ]
    assert release.raw_sourced == [*g.RAW_SOURCED_VALUES, h.FITSEQ_ERROR]


def test_the_hale_release_is_the_default_description() -> None:
    release = sp.hale_release()
    assert [a.screen_id for a in release.assays] == ["ATC1", "ATC2", "CON"]
    assert (release.control_screen, release.matrix_file) == ("CON", h.SD12)
    assert (release.n_backgrounds, release.n_control_guides) == (170, 83)
    assert release.n_control_guides_retained == 77
    assert release.subset_matrix_file == h.SD2
    assert release.shared_matrix_sha256 is None
    assert release.guide_library_sha256 is None


def test_every_level_passes_on_the_synthetic_store(
    store: g.CrispriSegregantGoldstein2025Dataset, tmp_path: Path
) -> None:
    report = _verify(store, tmp_path)
    failing = [(r.name, r.message) for r in report.results if not r.passed]
    assert failing == []
    assert report.levels_covered == {Level.L0, Level.L1, Level.L2, Level.L3, Level.L4}
    results = _by_name(report)
    assert results["count"].details["n_records"] == 9
    assert results["structural"].details["n_distinct_backgrounds"] == 4
    assert results["screen_partition"].details["per_screen"] == {"R_ATC": 4, "R_CON": 5}
    assert results["ledger_balance"].details["balance"] == {"R_ATC": 0, "R_CON": 0}
    norm = results["normalization_reproduced"].details
    assert norm["n_controls_kept"] == 1
    for screen in ("R_ATC", "R_CON"):
        assert norm["recomputed"][screen] == pytest.approx(0.1, abs=1e-15)
        assert norm["released"][screen] == pytest.approx(0.1, abs=1e-15)
    assert sorted(results["mosaic_round_trip"].details["n_blocks"]) == [
        "segA",
        "segB",
        "segC",
        "x_BY_BYx",
    ]
    assert results["environment_documented"].details["per_screen"] == {
        "R_ATC": ["anhydrotetracycline@0.25ug/mL"],
        "R_CON": [""],
    }
    assert results["reference_zero"].details["references"] == {
        "R_ATC": 0.0,
        "R_CON": 0.0,
    }
    assert results["matrix_shared_with_hale2024"].details["sha256"] == (
        g.RAW_FILES[g.MATRIX].sha256
    )
    assert "2/2 served guides" in results["guide_targets"].message
    # Hale 2024's subset rule has no second matrix to read here, and no mirror to audit
    assert "matrix_subset_agreement" not in results
    assert "sourced_values" not in results


def test_release_counts_and_pins_that_moved_fail(
    store: g.CrispriSegregantGoldstein2025Dataset, tmp_path: Path
) -> None:
    moved = sp.goldstein_release().model_copy(
        update={
            "n_control_guides": 3,
            "n_control_guides_retained": 2,
            "n_backgrounds": 5,
            "shared_matrix_sha256": "0" * 64,
            "guide_library_sha256": "0" * 64,
        }
    )
    report = _verify(store, tmp_path, moved)
    assert sorted(r.name for r in report.results if not r.passed) == [
        "guide_targets",
        "ledger_balance",
        "matrix_shared_with_hale2024",
        "mosaic_round_trip",
        "normalization_reproduced",
    ]
    results = _by_name(report)
    assert "2 control gRNAs ledgered (expected 3)" in results["ledger_balance"].message
    assert "(expected 5)" in results["mosaic_round_trip"].message
    assert "pinned sha256: False" in results["guide_targets"].message


def test_the_runner_verifies_goldstein_against_the_hale_guide_table(
    store: g.CrispriSegregantGoldstein2025Dataset,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The runner picks the Goldstein release and Hale 2024's mirrored guide table.

    The synthetic data root has no literature mirror, so the quote audit is replaced by
    a recorder of the roots and release the runner hands it; every other rule runs.
    """
    spec = runners.SEGREGANT_PERTURBATION_DATASETS[_NAME]
    # 3,063,933 R_ATC + 3,003,157 R_CON gene-targeting rows (the loader's own pin)
    assert spec["expected_count"] == 3063933 + 3003157 == 6067090
    assert spec["root"] == "data/torchcell/crispri_segregant_goldstein2025"
    assert spec["provenance"].sha256 == g.PAPER_MD_SHA256
    monkeypatch.setitem(spec, "expected_count", 9)
    monkeypatch.setattr(runners, "_genome", lambda data_root: syn.StubGenome())
    monkeypatch.setattr(runners, "_sgd_gene_set", lambda data_root: _SGD)
    seen: dict[str, Any] = {}

    def audit(library_root: Any, raw_root: Any, release: sp.Release) -> LevelResult:
        seen["roots"] = (str(library_root), str(raw_root))
        seen["control_screen"] = release.control_screen
        return LevelResult(
            level=Level.L3, name="sourced_values", passed=True, message="recorded"
        )

    monkeypatch.setattr(sp, "_l3_sourced_values", audit)
    report = runners.verify_segregant_perturbation_dataset(_NAME, str(tmp_path))
    assert seen == {
        "roots": (str(tmp_path / "torchcell-library"), str(tmp_path / "torchcell-raw")),
        "control_screen": "R_CON",
    }
    assert [(r.name, r.message) for r in report.results if not r.passed] == []
    assert report.levels_covered == {Level.L0, Level.L1, Level.L2, Level.L3, Level.L4}
    assert "2/2 served guides" in _by_name(report)["guide_targets"].message
    assert (Path(store.preprocess_dir) / "verification_report.json").exists()
