# tests/torchcell/sequence/genome/test_registry.py
# [[tests.torchcell.sequence.genome.test_registry]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/sequence/genome/test_registry.py
"""Pure tests for the genomes tier registry against a tmp_path tier.

2026.09.30 (Phase 16). The fixture is one assembly set ``test_set_v1`` under
``<tmp_path>/torchcell-genomes/`` holding ``genome.fsa`` (11 bytes: ``>chrI``, ``ACGT``, each line newline-terminated)
and ``orfs.fasta`` (13 bytes: ``>YAL001C``, ``ATG``), each pinned by the sha256 of those
bytes. Expected values, derived from the source: every resolved path is
``<data_root>/torchcell-genomes/<set>/<file>``; with no ``data_root`` the root comes from
``os.environ["DATA_ROOT"]`` after ``load_dotenv()`` (stubbed here) and a missing
``DATA_ROOT`` is a ``KeyError``, never a default; each refusal carries the seed hint
``rsync -a gilahyper:/scratch/projects/torchcell-scratch/torchcell-genomes/<set>/
<root>/<set>/`` or names the file, the pinned value and the value on disk.

2026.10.07. The four bacterial set ids (``scripts/provision_bacterial_genomes.py``) are
pinned to their literal strings, and each one is exercised against its own tmp tier
holding one fake member named like the real deposit (``<filename>`` plus a newline as the
bytes), so no test reads the deposited tier or touches the network.

2026.12.07. ``ecoli_B_BL21-DE3_ASM2266v1`` (the Jeong 2009 BL21(DE3) assembly) joins the
pinned ids and the per-set cases, with one fake GCA GFF member.

2026.12.08. The eleven yeast sets deposited by ``scripts/provision_yeast_genomes.py``
(eight NCBI GenBank assemblies, three Yue 2017 PacBio assemblies) are pinned to their
literal ids, and each runs the same tmp-tier cases over one fake GFF member named like
the real deposit.
"""

from __future__ import annotations

import hashlib
import os.path as osp
from pathlib import Path

import pytest

from torchcell.literature.manifest import ArtifactRecord
from torchcell.sequence.genome.registry import (
    BW25113_BACKGROUND_GENOTYPE,
    BW25113_BACKGROUND_LESIONS,
    ECOLI_B_BL21_DE3,
    ECOLI_B_REL606,
    ECOLI_K12_BW25113,
    ECOLI_K12_MG1655,
    ECOLI_K12_W3110,
    GO_RELEASE_20260805,
    PPUTIDA_KT2440,
    ROLE_ANNOTATION,
    ROLE_INDEX,
    ROLE_ONTOLOGY,
    ROLE_SEQUENCE,
    SCEREVISIAE_DBVPG6765_YUE2017,
    SCEREVISIAE_SK1_YUE2017,
    SCEREVISIAE_Y12_YUE2017,
    SCEREVISIAE_Y55,
    SCEREVISIAE_YJM320,
    SCEREVISIAE_YJM326,
    SCEREVISIAE_YJM428,
    SCEREVISIAE_YJM470,
    SCEREVISIAE_YJM789,
    SCEREVISIAE_YJM981,
    SCEREVISIAE_YJM1133,
    SENTINEL_ASSEMBLY_SETS,
    SGD_S288C_R64,
    GenomeIntegrityError,
    GenomeManifest,
    assembly_set_dir,
    deposit_assembly_set,
    extend_assembly_set,
    genomes_root,
    load_genome_manifest,
    resolve,
    verify_assembly_set,
)

SET = "test_set_v1"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _tier(tmp_path: Path) -> tuple[str, GenomeManifest]:
    """A tier with one set holding two files; returns (data_root, manifest)."""
    data_root = str(tmp_path)
    d = tmp_path / "torchcell-genomes" / SET
    d.mkdir(parents=True)
    a = b">chrI\nACGT\n"
    b = b">YAL001C\nATG\n"
    (d / "genome.fsa").write_bytes(a)
    (d / "orfs.fasta").write_bytes(b)
    manifest = GenomeManifest(
        assembly_set=SET,
        organism="Saccharomyces cerevisiae",
        strain_or_population="S288C",
        source="test",
        release="v1",
        files=[
            ArtifactRecord(
                path="genome.fsa", role=ROLE_SEQUENCE, bytes=len(a), sha256=_sha(a)
            ),
            ArtifactRecord(
                path="orfs.fasta", role=ROLE_SEQUENCE, bytes=len(b), sha256=_sha(b)
            ),
        ],
        provenance_complete=False,
        created_at="2026-09-14T00:00:00+00:00",
        notes="test fixture; no retrieval",
    )
    return data_root, manifest


def test_deposit_then_round_trip(tmp_path: Path) -> None:
    data_root, manifest = _tier(tmp_path)
    path = deposit_assembly_set(manifest, data_root=data_root)
    assert osp.isfile(path)
    loaded = load_genome_manifest(SET, data_root=data_root)
    assert loaded == manifest
    assert genomes_root(data_root) == osp.join(data_root, "torchcell-genomes")


def test_resolve_returns_absolute_verified_path(tmp_path: Path) -> None:
    data_root, manifest = _tier(tmp_path)
    deposit_assembly_set(manifest, data_root=data_root)
    p = resolve(SET, "genome.fsa", data_root=data_root)
    assert osp.isabs(p)
    assert p == osp.join(data_root, "torchcell-genomes", SET, "genome.fsa")
    assert verify_assembly_set(SET, data_root=data_root) == {
        "genome.fsa": manifest.files[0].sha256,
        "orfs.fasta": manifest.files[1].sha256,
    }


def test_flipped_byte_raises_integrity_error(tmp_path: Path) -> None:
    data_root, manifest = _tier(tmp_path)
    deposit_assembly_set(manifest, data_root=data_root)
    target = Path(data_root) / "torchcell-genomes" / SET / "orfs.fasta"
    target.write_bytes(b">YAL001C\nATC\n")
    with pytest.raises(GenomeIntegrityError):
        resolve(SET, "orfs.fasta", data_root=data_root)
    assert resolve(SET, "orfs.fasta", verify=False, data_root=data_root) == str(target)
    with pytest.raises(GenomeIntegrityError):
        verify_assembly_set(SET, data_root=data_root)


def test_missing_set_names_the_rsync(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="rsync -a"):
        resolve("absent_set", "x", data_root=str(tmp_path))


def test_unlisted_file_raises_key_error(tmp_path: Path) -> None:
    data_root, manifest = _tier(tmp_path)
    deposit_assembly_set(manifest, data_root=data_root)
    with pytest.raises(KeyError):
        resolve(SET, "not_listed.fa", data_root=data_root)


def test_deposit_refuses_overwrite_and_wrong_hashes(tmp_path: Path) -> None:
    data_root, manifest = _tier(tmp_path)
    deposit_assembly_set(manifest, data_root=data_root)
    with pytest.raises(FileExistsError):
        deposit_assembly_set(manifest, data_root=data_root)
    data_root2, manifest2 = _tier(tmp_path / "second")
    wrong = manifest2.model_copy(
        update={
            "files": [
                manifest2.files[0].model_copy(update={"sha256": "0" * 64}),
                manifest2.files[1],
            ]
        }
    )
    with pytest.raises(GenomeIntegrityError):
        deposit_assembly_set(wrong, data_root=data_root2)
    assert not osp.exists(
        osp.join(data_root2, "torchcell-genomes", SET, "manifest.json")
    )


def test_bloom_sentinel_maps_to_the_sgd_set() -> None:
    sentinel = "S288C_reference_genome_R64-4-1_20230830 (SGD; torchcell reference)"
    assert SENTINEL_ASSEMBLY_SETS[sentinel] == SGD_S288C_R64


def _hint(root: str, assembly_set: str) -> str:
    return (
        f"assembly set {assembly_set!r} is not present under {root}; seed it with: "
        "rsync -a gilahyper:/scratch/projects/torchcell-scratch/torchcell-genomes/"
        f"{assembly_set}/ {root}/{assembly_set}/ "
        "(or fetch it with torchcell.sequence.genome.standard.fetch_assembly_set)"
    )


def test_genomes_root_reads_data_root_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No explicit root: ``load_dotenv()`` runs once, then ``DATA_ROOT`` is read."""
    calls: list[int] = []
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: calls.append(1))
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    assert genomes_root() == f"{tmp_path}/torchcell-genomes"
    assert calls == [1]
    assert assembly_set_dir(SET) == f"{tmp_path}/torchcell-genomes/{SET}"


def test_genomes_root_without_data_root_has_no_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unset ``DATA_ROOT`` raises ``KeyError('DATA_ROOT')``; no legacy path is tried."""
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    monkeypatch.delenv("DATA_ROOT", raising=False)
    with pytest.raises(KeyError) as err:
        genomes_root()
    assert err.value.args == ("DATA_ROOT",)


def test_resolve_refusals_carry_exact_messages(tmp_path: Path) -> None:
    """Absent set: the seed hint. Unlisted file: set and name. Deleted file: both."""
    data_root, manifest = _tier(tmp_path)
    root = f"{data_root}/torchcell-genomes"
    with pytest.raises(FileNotFoundError) as absent:
        resolve("absent_set", "x", data_root=data_root)
    assert str(absent.value) == _hint(root, "absent_set")
    deposit_assembly_set(manifest, data_root=data_root)
    with pytest.raises(KeyError) as unlisted:
        resolve(SET, "not_listed.fa", data_root=data_root)
    assert unlisted.value.args == (f"{SET}: 'not_listed.fa' is not in the manifest",)
    (tmp_path / "torchcell-genomes" / SET / "orfs.fasta").unlink()
    with pytest.raises(FileNotFoundError) as gone:
        resolve(SET, "orfs.fasta", data_root=data_root)
    assert str(gone.value) == (
        f"{SET}/orfs.fasta is in the manifest but not on disk; " + _hint(root, SET)
    )
    assert resolve(SET, "genome.fsa", data_root=data_root) == f"{root}/{SET}/genome.fsa"


def test_resolve_integrity_error_names_both_hashes(tmp_path: Path) -> None:
    """A flipped base: the message states the disk sha256 and the pinned one."""
    data_root, manifest = _tier(tmp_path)
    deposit_assembly_set(manifest, data_root=data_root)
    flipped = b">YAL001C\nATC\n"
    (tmp_path / "torchcell-genomes" / SET / "orfs.fasta").write_bytes(flipped)
    with pytest.raises(GenomeIntegrityError) as err:
        resolve(SET, "orfs.fasta", data_root=data_root)
    assert str(err.value) == (
        f"{SET}/orfs.fasta: sha256 {_sha(flipped)} on disk, manifest pins "
        f"{_sha(b'>YAL001C\nATG\n')}"
    )


def test_load_manifest_refuses_a_manifest_naming_another_set(tmp_path: Path) -> None:
    """A manifest copied into the wrong directory is refused, naming both sets."""
    data_root, manifest = _tier(tmp_path)
    deposit_assembly_set(manifest, data_root=data_root)
    moved = tmp_path / "torchcell-genomes" / "other_set"
    (tmp_path / "torchcell-genomes" / SET).rename(moved)
    with pytest.raises(GenomeIntegrityError) as err:
        load_genome_manifest("other_set", data_root=data_root)
    assert str(err.value) == (
        f"{moved}/manifest.json names assembly set {SET!r}, not 'other_set'"
    )


def test_record_selects_by_path_and_names_a_missing_file() -> None:
    """``record`` returns the record whose ``path`` matches, not the first one, and a
    name the manifest does not list raises ``KeyError`` whose message names the
    assembly set and the file (registry.py line 93).
    """
    manifest = GenomeManifest(
        assembly_set="s",
        organism="o",
        strain_or_population="p",
        source="src",
        release="r",
        files=[
            ArtifactRecord(path="a.fa", role=ROLE_SEQUENCE, bytes=3, sha256="a" * 64),
            ArtifactRecord(path="b.fa", role=ROLE_SEQUENCE, bytes=4, sha256="b" * 64),
        ],
        provenance_complete=True,
        created_at="t",
    )
    assert manifest.record("b.fa").bytes == 4
    with pytest.raises(KeyError) as excinfo:
        manifest.record("c.fa")
    assert excinfo.value.args == ("s: 'c.fa' is not in the manifest",)


def test_deposit_refuses_empty_missing_and_wrong_size(tmp_path: Path) -> None:
    """Each deposit refusal is exact, and none of them writes a manifest.

    A record whose sha256 matches but whose ``bytes`` is 12 for the 11-byte
    ``genome.fsa`` is refused on size.
    """
    data_root, manifest = _tier(tmp_path)
    manifest_path = tmp_path / "torchcell-genomes" / SET / "manifest.json"
    with pytest.raises(ValueError) as empty:
        deposit_assembly_set(manifest.model_copy(update={"files": []}), data_root)
    assert str(empty.value) == f"{SET}: a manifest must list its files"
    ghost = manifest.files[0].model_copy(update={"path": "ghost.fa"})
    with pytest.raises(FileNotFoundError) as missing:
        deposit_assembly_set(manifest.model_copy(update={"files": [ghost]}), data_root)
    assert str(missing.value) == f"{SET}/ghost.fa is not on disk"
    wrong_size = manifest.files[0].model_copy(update={"bytes": 12})
    with pytest.raises(GenomeIntegrityError) as size:
        deposit_assembly_set(
            manifest.model_copy(update={"files": [wrong_size]}), data_root
        )
    assert str(size.value) == f"{SET}/genome.fsa: record says 12 bytes, disk has 11"
    wrong_hash = manifest.files[1].model_copy(update={"sha256": "0" * 64})
    with pytest.raises(GenomeIntegrityError) as bad_hash:
        deposit_assembly_set(
            manifest.model_copy(update={"files": [wrong_hash]}), data_root
        )
    assert str(bad_hash.value) == (
        f"{SET}/orfs.fasta: record pins {'0' * 64}, disk has {_sha(b'>YAL001C\nATG\n')}"
    )
    assert not manifest_path.exists()
    written = deposit_assembly_set(manifest, data_root)
    assert written == str(manifest_path)
    with pytest.raises(FileExistsError) as again:
        deposit_assembly_set(manifest, data_root)
    assert str(again.value) == (
        f"{manifest_path} exists; a deposited manifest is never rewritten"
    )


#: One member per bacterial set, named like the deposited file, with its deposited role.
BACTERIAL_MEMBERS = [
    (ECOLI_K12_MG1655, "GCA_000005845.2_ASM584v2_genomic.gbff.gz", ROLE_ANNOTATION),
    (ECOLI_K12_BW25113, "GCA_000750555.1_ASM75055v1_genomic.fna.gz", ROLE_SEQUENCE),
    (PPUTIDA_KT2440, "109.P_putida_KT2440.goa", ROLE_ANNOTATION),
    (ECOLI_K12_W3110, "GCF_000010245.2_ASM1024v1_assembly_report.txt", ROLE_INDEX),
    (ECOLI_B_BL21_DE3, "GCA_000022665.2_ASM2266v1_genomic.gff.gz", ROLE_ANNOTATION),
    (GO_RELEASE_20260805, "go-basic.obo", ROLE_ONTOLOGY),
]


def _bacterial_tier(tmp_path: Path, assembly_set: str, filename: str, role: str) -> str:
    """Deposit ``assembly_set`` holding one fake member; return the data root."""
    d = tmp_path / "torchcell-genomes" / assembly_set
    d.mkdir(parents=True)
    data = f"{filename}\n".encode()
    (d / filename).write_bytes(data)
    deposit_assembly_set(
        GenomeManifest(
            assembly_set=assembly_set,
            organism="test",
            strain_or_population="test",
            source="test",
            release="test",
            files=[
                ArtifactRecord(
                    path=filename, role=role, bytes=len(data), sha256=_sha(data)
                )
            ],
            provenance_complete=False,
            created_at="2026-10-07T00:00:00+00:00",
        ),
        data_root=str(tmp_path),
    )
    return str(tmp_path)


def test_bacterial_set_ids_are_the_deposited_directory_names() -> None:
    """The ids are the tier directory names the provisioning script deposited."""
    assert ECOLI_K12_MG1655 == "ecoli_K12_MG1655_ASM584v2"
    assert ECOLI_K12_BW25113 == "ecoli_K12_BW25113_ASM75055v1"
    assert PPUTIDA_KT2440 == "pputida_KT2440_ASM756v2"
    assert ECOLI_B_REL606 == "ecoli_B_REL606_ASM1798v1"
    assert ECOLI_K12_W3110 == "ecoli_K12_W3110_ASM1024v1"
    assert ECOLI_B_BL21_DE3 == "ecoli_B_BL21-DE3_ASM2266v1"
    assert GO_RELEASE_20260805 == "go_release_2026-08-05"
    assert ROLE_ONTOLOGY == "ontology"


@pytest.mark.parametrize(("assembly_set", "filename", "role"), BACTERIAL_MEMBERS)
def test_bacterial_set_resolves_and_verifies(
    tmp_path: Path, assembly_set: str, filename: str, role: str
) -> None:
    """Each id resolves to ``<root>/torchcell-genomes/<id>/<file>`` with its sha256."""
    data_root = _bacterial_tier(tmp_path, assembly_set, filename, role)
    expected = f"{tmp_path}/torchcell-genomes/{assembly_set}/{filename}"
    assert resolve(assembly_set, filename, data_root=data_root) == expected
    assert verify_assembly_set(assembly_set, data_root=data_root) == {
        filename: _sha(f"{filename}\n".encode())
    }
    assert load_genome_manifest(assembly_set, data_root).record(filename).role == role


@pytest.mark.parametrize(("assembly_set", "filename", "role"), BACTERIAL_MEMBERS)
def test_bacterial_set_corrupted_copy_raises_integrity_error(
    tmp_path: Path, assembly_set: str, filename: str, role: str
) -> None:
    """One appended byte on disk: ``resolve`` names both digests and refuses."""
    data_root = _bacterial_tier(tmp_path, assembly_set, filename, role)
    pinned = _sha(f"{filename}\n".encode())
    corrupted = f"{filename}\nX".encode()
    (tmp_path / "torchcell-genomes" / assembly_set / filename).write_bytes(corrupted)
    with pytest.raises(GenomeIntegrityError) as err:
        resolve(assembly_set, filename, data_root=data_root)
    assert str(err.value) == (
        f"{assembly_set}/{filename}: sha256 {_sha(corrupted)} on disk, manifest pins "
        f"{pinned}"
    )


@pytest.mark.parametrize(
    ("assembly_set", "filename"), [(s, f) for s, f, _ in BACTERIAL_MEMBERS]
)
def test_absent_bacterial_set_names_the_rsync(
    tmp_path: Path, assembly_set: str, filename: str
) -> None:
    """A machine without the set gets the rsync from the canonical host, exactly."""
    with pytest.raises(FileNotFoundError) as err:
        resolve(assembly_set, filename, data_root=str(tmp_path))
    assert str(err.value) == _hint(f"{tmp_path}/torchcell-genomes", assembly_set)


# --------------------------------------------------------------------------- #
# 2026.10.11: extend_assembly_set (Peter 2018 loss-of-function matrices). A third file
# ``lof.tab`` (bytes ``gene\tAAA\nYAL001C\t1\n``, 19 bytes) is appended to the
# deposited two-file set; the two original records must come back unchanged.
# --------------------------------------------------------------------------- #
_LOF = b"gene\tAAA\nYAL001C\t1\n"


def _lof_record(**update: object) -> ArtifactRecord:
    record = ArtifactRecord(
        path="lof.tab", role="matrix", bytes=len(_LOF), sha256=_sha(_LOF)
    )
    return record.model_copy(update=update)


def test_extend_appends_and_keeps_every_existing_record(tmp_path: Path) -> None:
    data_root, manifest = _tier(tmp_path)
    deposit_assembly_set(manifest, data_root=data_root)
    (Path(data_root) / "torchcell-genomes" / SET / "lof.tab").write_bytes(_LOF)
    path = extend_assembly_set(SET, [_lof_record()], data_root=data_root)
    assert path == osp.join(data_root, "torchcell-genomes", SET, "manifest.json")
    loaded = load_genome_manifest(SET, data_root=data_root)
    assert loaded.files == [*manifest.files, _lof_record()]
    assert loaded.model_copy(update={"files": manifest.files}) == manifest
    assert len(_LOF) == 19
    assert resolve(SET, "lof.tab", data_root=data_root).endswith("lof.tab")


def test_extend_refusals(tmp_path: Path) -> None:
    data_root, manifest = _tier(tmp_path)
    deposit_assembly_set(manifest, data_root=data_root)
    with pytest.raises(ValueError, match="no files to add"):
        extend_assembly_set(SET, [], data_root=data_root)
    with pytest.raises(
        FileExistsError, match=r"\['genome.fsa'\] already in the manifest"
    ):
        extend_assembly_set(SET, [manifest.files[0]], data_root=data_root)
    with pytest.raises(FileNotFoundError, match="test_set_v1/lof.tab is not on disk"):
        extend_assembly_set(SET, [_lof_record()], data_root=data_root)
    (Path(data_root) / "torchcell-genomes" / SET / "lof.tab").write_bytes(_LOF)
    with pytest.raises(GenomeIntegrityError, match="record pins 0000"):
        extend_assembly_set(SET, [_lof_record(sha256="0" * 64)], data_root=data_root)
    with pytest.raises(GenomeIntegrityError, match="record says 3 bytes, disk has 19"):
        extend_assembly_set(SET, [_lof_record(bytes=3)], data_root=data_root)
    with pytest.raises(FileNotFoundError, match="rsync -a"):
        extend_assembly_set("absent_set", [_lof_record()], data_root=data_root)
    assert load_genome_manifest(SET, data_root=data_root) == manifest


@pytest.mark.data
def test_the_bw25113_genotype_is_verbatim_from_the_deposited_genbank_bytes() -> None:
    """The background-genotype constant is a substring of the sha256-pinned file.

    The constant's provenance is the tier, not a paper: it is read from the ``/note``
    qualifier of the ``source`` feature of BW25113's deposited GenBank flat file, whose
    bytes ``resolve`` verifies against the manifest's sha256 on every call. So this
    reads the real bytes rather than trusting the string in the registry. The test moved
    here with the constant, which left ``schema.py`` because a strain's genotype is data
    about one deposited assembly set and not a record contract.

    Data-gated: it needs the genomes tier, so it runs under ``--data`` with the real
    ``DATA_ROOT`` exported (``tests/conftest.py`` otherwise points ``DATA_ROOT`` at a
    sentinel path, and the registry deliberately has no fallback to a legacy location).
    """
    import gzip

    path = resolve(ECOLI_K12_BW25113, "GCA_000750555.1_ASM75055v1_genomic.gbff.gz")
    with gzip.open(path, "rt") as handle:
        header = handle.read(200_000)
    flattened = " ".join(header.split())
    assert BW25113_BACKGROUND_GENOTYPE in flattened
    assert f"genotype: {BW25113_BACKGROUND_GENOTYPE}" in flattened
    # the split-out lesions reconstruct the statement exactly, in order
    assert " ".join(BW25113_BACKGROUND_LESIONS) == BW25113_BACKGROUND_GENOTYPE


# --------------------------------------------------------------------------- #
# 2026.12.08: the annotated yeast host sets (scripts/provision_yeast_genomes.py)
# --------------------------------------------------------------------------- #
YEAST_HOST_SETS = [
    (
        SCEREVISIAE_YJM789,
        "scerevisiae_YJM789_ASM18143v1",
        "GCA_000181435.1_ASM18143v1_genomic.gff.gz",
    ),
    (
        SCEREVISIAE_YJM320,
        "scerevisiae_YJM320_Sc_YJM320_v1",
        "GCA_000975885.2_Sc_YJM320_v1_genomic.gff.gz",
    ),
    (
        SCEREVISIAE_YJM326,
        "scerevisiae_YJM326_Sc_YJM326_v1",
        "GCA_000975915.3_Sc_YJM326_v1_genomic.gff.gz",
    ),
    (
        SCEREVISIAE_YJM428,
        "scerevisiae_YJM428_Sc_YJM428_v1",
        "GCA_000975945.2_Sc_YJM428_v1_genomic.gff.gz",
    ),
    (
        SCEREVISIAE_YJM470,
        "scerevisiae_YJM470_Sc_YJM470_v1",
        "GCA_000976095.2_Sc_YJM470_v1_genomic.gff.gz",
    ),
    (
        SCEREVISIAE_YJM981,
        "scerevisiae_YJM981_Sc_YJM981_v1",
        "GCA_000976515.2_Sc_YJM981_v1_genomic.gff.gz",
    ),
    (
        SCEREVISIAE_YJM1133,
        "scerevisiae_YJM1133_Sc_YJM1133_v1",
        "GCA_000976695.3_Sc_YJM1133_v1_genomic.gff.gz",
    ),
    (
        SCEREVISIAE_Y55,
        "scerevisiae_Y55_Y55_Assembly_v2",
        "GCA_903819135.2_Y55_Assembly_v2_genomic.gff.gz",
    ),
    (
        SCEREVISIAE_DBVPG6765_YUE2017,
        "scerevisiae_DBVPG6765_yue2017",
        "DBVPG6765.all_feature.gff.gz",
    ),
    (SCEREVISIAE_Y12_YUE2017, "scerevisiae_Y12_yue2017", "Y12.all_feature.gff.gz"),
    (SCEREVISIAE_SK1_YUE2017, "scerevisiae_SK1_yue2017", "SK1.all_feature.gff.gz"),
]


@pytest.mark.parametrize(("assembly_set", "literal", "filename"), YEAST_HOST_SETS)
def test_yeast_host_set_id_resolves_and_refuses_a_corrupted_copy(
    tmp_path: Path, assembly_set: str, literal: str, filename: str
) -> None:
    """The id is the deposited directory name; its member resolves, then fails closed.

    Expected path ``<root>/torchcell-genomes/<id>/<file>`` and sha256 of the fake
    member's bytes (``<file>`` plus a newline); one appended byte makes ``resolve``
    raise ``GenomeIntegrityError`` naming the member.
    """
    assert assembly_set == literal
    data_root = _bacterial_tier(tmp_path, assembly_set, filename, ROLE_ANNOTATION)
    path = f"{tmp_path}/torchcell-genomes/{literal}/{filename}"
    assert resolve(assembly_set, filename, data_root=data_root) == path
    assert verify_assembly_set(assembly_set, data_root=data_root) == {
        filename: _sha(f"{filename}\n".encode())
    }
    with open(path, "ab") as handle:
        handle.write(b"x")
    with pytest.raises(GenomeIntegrityError, match=filename.replace(".", r"\.")):
        resolve(assembly_set, filename, data_root=data_root)


def test_the_yeast_host_set_ids_are_distinct() -> None:
    """Eleven sets, eleven ids: no two strains share a directory."""
    assert len({literal for _, literal, _ in YEAST_HOST_SETS}) == 11
