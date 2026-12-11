# tests/torchcell/scripts/test_provision_yeast_derived_annotation.py
# [[tests.torchcell.scripts.test_provision_yeast_derived_annotation]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/scripts/test_provision_yeast_derived_annotation.py
"""``scripts/provision_yeast_derived_annotation.py``: fetch gate, lift, labeled deposit.

Hermetic: the retriever is stubbed, the tier is a ``tmp_path`` one holding a 60-base
stand-in for the SGD set, and Liftoff and minimap2 are stub executables. What is checked
is what keeps a derived annotation from being mistaken for a released one: the fetch
refuses an assembly NCBI annotates, the derived GFF is deposited under the role
``derived_annotation`` with a derivation record the manifest validates, and the host
gate admits a host on a derived set as annotated while flagging the annotation as
derived (decided 2026-12-10 on the owner's delegation) and, since 2026-12-11, as
readable (``torchcell/sequence/genome/scerevisiae/derived.py``); a set with neither a
released nor a derived annotation is still sent to the annotation backlog.

The stand-in reference is ``chrA`` with ``G1`` (CDS 1..12 = ATGAAACCCTAA, Verified) and
``G2`` (CDS 21..32, minus strand, Dubious). The stub Liftoff places ``G1`` at 3..14 of
the target ``tgtA`` = GGATGAACCCCTAA and lists ``G2`` as unplaced.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import stat
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from scripts import provision_yeast_derived_annotation as p
from scripts.provision_yeast_genomes import MD5_LISTING, deposit
from torchcell.candidates import gates
from torchcell.candidates.gates import CandidateRow
from torchcell.candidates.verdict import worst_g2_outcome
from torchcell.literature.manifest import ArtifactRecord, sha256_file
from torchcell.literature.retrieve import RETRIEVERS
from torchcell.sequence.genome.derived_annotation import (
    DERIVED_GFF_SOURCE,
    DerivedAnnotationRecord,
    is_derived_gff,
    read_gene_models,
)
from torchcell.sequence.genome.registry import (
    ROLE_ANNOTATION,
    ROLE_DERIVED_ANNOTATION,
    ROLE_DERIVED_ANNOTATION_REPORT,
    ROLE_INDEX,
    ROLE_SEQUENCE,
    SCEREVISIAE_DERIVED_ANNOTATION_SETS,
    SGD_S288C_R64,
    GenomeManifest,
    assembly_set_dir,
    deposit_assembly_set,
    load_genome_manifest,
    resolve,
)

SPEC = p.SPECS["scerevisiae_W303_ASM216351v1"]
REFERENCE = "ATGAAACCCTAA" + "CCCCCCCC" + "TCAAAACCCCAT" + "C" * 28
SGD_GFF_TEXT = (
    "##gff-version 3\n"
    "chrA\tSGD\tgene\t1\t12\t.\t+\t.\tID=G1\n"
    "chrA\tSGD\tmRNA\t1\t12\t.\t+\t.\tID=G1_mRNA;Parent=G1\n"
    "chrA\tSGD\tCDS\t1\t12\t.\t+\t0\tParent=G1_mRNA;orf_classification=Verified\n"
    "chrA\tSGD\tgene\t21\t32\t.\t-\t.\tID=G2\n"
    "chrA\tSGD\tmRNA\t21\t32\t.\t-\t.\tID=G2_mRNA;Parent=G2\n"
    "chrA\tSGD\tCDS\t21\t32\t.\t-\t0\tParent=G2_mRNA;orf_classification=Dubious\n"
    "##FASTA\n>chrA\n" + REFERENCE + "\n"
)


def yeast_row() -> CandidateRow:
    """A yeast candidate row whose own text names no host."""
    return CandidateRow(
        table="yeast",
        name="row",
        organism="S. cerevisiae",
        status="candidate",
        klass="Natural variation",
        seq_basis="reference-only",
        url="https://doi.org/10.1000/yeast",
        accession="",
        accession_confirmed=None,
        text="a lab strain",
    )


def _gz(text: str) -> bytes:
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as handle:
        handle.write(text.encode())
    return buffer.getvalue()


FASTA = _gz(">tgtA\nGGATGAACCCCTAA\n")


def _members(spec: p.FastaOnlyAssemblySpec) -> dict[str, bytes]:
    """The two NCBI members of a FASTA-only set, as the stub serves them."""
    return {spec.fasta: FASTA, f"{spec.stem}_assembly_report.txt": b"report"}


MEMBERS = _members(SPEC)
REGION_GFF = _gz("tgtA\tGenbank\tregion\t1\t14\t.\t+\t.\tID=tgtA:1..14\n")
GENE_GFF = _gz("tgtA\tGenbank\tgene\t3\t14\t.\t+\t.\tID=gene-X\n")


def _md5(data: bytes) -> str:
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


def _serve(monkeypatch: pytest.MonkeyPatch, payloads: dict[str, bytes]) -> None:
    """Stub the direct-URL retriever; the md5 listing names every payload."""
    listing = "".join(f"{_md5(v)}  ./{k}\n" for k, v in payloads.items()).encode()

    def fetch(url: str, *args: Any, **kwargs: Any) -> bytes:
        name = url.rsplit("/", 1)[-1]
        return listing if name == MD5_LISTING else payloads[name]

    monkeypatch.setitem(RETRIEVERS, "torchcell.literature.retrieve.direct_url", fetch)


def _stub(path: Path, body: str) -> Path:
    path.write_text("#!/bin/bash\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _tier(tmp_path: Path) -> str:
    """A tmp tier holding the stand-in SGD set under the real set id and file name."""
    root = str(tmp_path / "data")
    directory = Path(assembly_set_dir(SGD_S288C_R64, root))
    directory.mkdir(parents=True)
    path = directory / p.SGD_GFF
    path.write_text(SGD_GFF_TEXT)
    deposit_assembly_set(
        GenomeManifest(
            assembly_set=SGD_S288C_R64,
            organism="Saccharomyces cerevisiae",
            strain_or_population="S288C",
            source="SGD",
            release="test",
            files=[
                ArtifactRecord(
                    path=p.SGD_GFF,
                    role=ROLE_ANNOTATION,
                    bytes=path.stat().st_size,
                    sha256=sha256_file(path),
                )
            ],
            provenance_complete=False,
            created_at="2026-12-08",
        ),
        root,
    )
    return root


def _lifted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spec: p.FastaOnlyAssemblySpec = SPEC,
) -> tuple[Path, str]:
    """Fetch (stubbed), then lift with the stub tools; return (staged, data_root)."""
    _serve(monkeypatch, _members(spec))
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    root = _tier(tmp_path)
    staged = tmp_path / "staged"
    p.fetch_set(spec, staged)
    gff = (
        "tgtA\\tLiftoff\\tgene\\t3\\t14\\t.\\t+\\t.\\tID=G1\\n"
        "tgtA\\tLiftoff\\tCDS\\t3\\t14\\t.\\t+\\t.\\tID=CDS_1;Parent=G1;"
        "orf_classification=Verified\\n"
    )
    liftoff = _stub(
        tmp_path / "liftoff",
        'if [ "$1" = "--version" ]; then echo v1.6.3; exit 0; fi\n'
        f"printf '{gff}' > lifted.gff\necho G2 > unplaced_features.txt\n",
    )
    minimap2 = _stub(tmp_path / "minimap2", "echo 2.31-r1302\n")
    p.lift(
        spec,
        staged,
        tmp_path / "work" / spec.assembly_set,
        liftoff=liftoff,
        minimap2=minimap2,
        threads=1,
        data_root=root,
    )
    return staged, root


def test_the_specs_are_the_registrys_fourteen_derived_sets() -> None:
    """Fourteen FASTA-only assemblies; each set id is in the registry, in order."""
    assert tuple(p.SPECS) == SCEREVISIAE_DERIVED_ANNOTATION_SETS
    assert len(p.SPECS) == 14
    assert len({spec.accession for spec in p.SPECS.values()}) == 14
    assert p.SPECS["scerevisiae_EthanolRed_ASM2925590v1"].strain == "Ethanol Red"


def test_a_spec_fetches_the_sequence_and_report_and_names_the_derived_files() -> None:
    """Two NCBI members; the derived members say DERIVED and name the source set."""
    assert SPEC.members == {
        "GCA_002163515.1_ASM216351v1_genomic.fna.gz": ROLE_SEQUENCE,
        "GCA_002163515.1_ASM216351v1_assembly_report.txt": ROLE_INDEX,
    }
    assert SPEC.derived_gff == (
        "GCA_002163515.1_ASM216351v1_genomic."
        "DERIVED_liftoff_from_sgd_S288C_R64-4-1_20230830.gff3.gz"
    )
    assert SPEC.unplaced == (
        "GCA_002163515.1_ASM216351v1_genomic.DERIVED_liftoff_unplaced_features.txt"
    )
    assert SPEC.directory_url.endswith("GCA/002/163/515/GCA_002163515.1_ASM216351v1")


def test_the_gates_declare_every_derived_set_derived_readable_and_none_released() -> (
    None
):
    """Derived is its own declaration: never in the released-annotation sets. Since
    2026-12-11 every derived set is readable, each by the class ``derived.py`` binds.
    """
    from torchcell.sequence.genome.scerevisiae.derived import DERIVED_ANNOTATION_GENOMES

    derived = set(SCEREVISIAE_DERIVED_ANNOTATION_SETS)
    assert gates.DERIVED_ANNOTATION_ASSEMBLY_SETS == derived
    assert derived.isdisjoint(gates.ANNOTATED_ASSEMBLY_SETS)
    assert derived <= gates.READABLE_ASSEMBLY_SETS
    assert set(DERIVED_ANNOTATION_GENOMES) == derived
    assert {
        token.name: token.assembly_set
        for token in gates.HOSTS
        if token.assembly_set in derived
    } == {
        "W303": "scerevisiae_W303_ASM216351v1",
        "YPH499": "scerevisiae_YPH499_ScYPH499_1.0",
    }


@pytest.mark.parametrize(
    ("assembly_set", "written", "host_name"),
    [
        ("scerevisiae_W303_ASM216351v1", "W303-1A", "W303"),
        ("scerevisiae_YPH499_ScYPH499_1.0", "YPH499", "YPH499"),
    ],
)
def test_the_host_gate_admits_a_derived_set_reads_it_and_flags_it_derived(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    assembly_set: str,
    written: str,
    host_name: str,
) -> None:
    """W303 and YPH499 on their deposited derived sets: annotated, readable, labeled.

    Until 2026-12-11 no genome class read a derived set and G2 stopped at
    ``blocked:ingest``; ``derived.py`` reads all fourteen, so the row passes and the
    reason still says the annotation is derived, with the mitochondrial caveat.
    """
    spec = p.SPECS[assembly_set]
    staged, root = _lifted(tmp_path, monkeypatch, spec)
    deposit(p.derived_manifest(spec, staged), staged, root)
    host = gates.probe_host(host_name, root)
    assert (host.assembly_set, host.resolvable, host.annotated, host.readable) == (
        assembly_set,
        True,
        True,
        True,
    )
    derived = host.derived_annotation
    assert derived is not None
    assert (derived.tool, derived.tool_version, derived.python_hash_seed) == (
        "Liftoff",
        "v1.6.3",
        "0",
    )
    assert (derived.output, derived.slurm_job_id, derived.validation_job) == (
        spec.derived_gff,
        "4242",
        "8927",
    )
    # The stub lift places G1 (Verified) intact and leaves G2 (Dubious) unplaced.
    assert (
        derived.verified_orfs,
        derived.verified_lifted,
        derived.verified_intact,
    ) == (1, 1, 1)
    assert derived.caveats[0].startswith("NOT A RELEASED ANNOTATION")
    assert derived.caveats[1] == (
        "mitochondrial gene models are not usable as they stand: on 4 assemblies "
        "with their own annotation (job 8927) only 13 to 15 of the 26 to 28 "
        "mitochondrial ORFs that lifted were intact"
    )
    assert derived.caveats[2] == (
        "no mitochondrial ORF was placed on this assembly (0 of 0)"
    )
    assert worst_g2_outcome((host,)) == "resolvable_readable"
    run = gates.evaluate_g2(
        yeast_row(), root, source_kind="primary", stated_hosts=(written,)
    )
    assert (run.result.outcome, run.result.blocked_kind) == ("pass", None)
    assert run.record is not None and run.record.outcome == "resolvable_readable"
    assert [(h.name, h.derived_annotation) for h in run.record.hosts] == [
        (host_name, derived)
    ]
    edits = (
        f"; the source writes {written!r}, which is that reference plus the edits "
        "the loader states"
        if written != host_name
        else ""
    )
    assert run.result.reason == (
        f"assembly_set: {host_name} -> {assembly_set} resolves and reads; its "
        "annotation is DERIVED, not released: a Liftoff v1.6.3 liftover of "
        "sgd_S288C_R64-4-1_20230830 (job 4242), 1 of 1 Verified ORFs placed and 1 "
        "intact; the method's exact-CDS agreement with released annotations is "
        "95.2% to 99.3% (job 8927); "
        + derived.caveats[1]
        + "; "
        + derived.caveats[2]
        + edits
    )


def test_a_set_with_neither_annotation_still_goes_to_the_annotation_backlog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The FASTA alone, not declared derived: G2 is blocked on annotation, as before."""
    _serve(monkeypatch, MEMBERS)
    root = _tier(tmp_path)
    staged = tmp_path / "staged"
    deposit(p.fetch_set(SPEC, staged), staged, root)
    monkeypatch.setattr(gates, "DERIVED_ANNOTATION_ASSEMBLY_SETS", frozenset())
    host = gates.probe_host("W303", root)
    assert (host.resolvable, host.annotated, host.derived_annotation) == (
        True,
        False,
        None,
    )
    run = gates.evaluate_g2(
        yeast_row(), root, source_kind="primary", stated_hosts=("W303",)
    )
    assert (run.result.outcome, run.result.blocked_kind) == ("blocked", "annotation")
    assert run.record is not None and run.record.outcome == "resolvable_unannotated"


def test_a_set_declared_derived_whose_bytes_say_otherwise_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The declaration and the manifest disagree: the gate refuses to pick one."""
    _serve(monkeypatch, MEMBERS)
    root = _tier(tmp_path)
    staged = tmp_path / "staged"
    deposit(p.fetch_set(SPEC, staged), staged, root)
    with pytest.raises(ValueError, match=r"declared derived, but its manifest's "):
        gates.probe_host("W303", root)


def test_fetch_accepts_an_ncbi_gff_that_holds_only_region_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NCBI's region-only GFF is not an annotation; it is checked and not deposited."""
    _serve(monkeypatch, {**MEMBERS, f"{SPEC.stem}_genomic.gff.gz": REGION_GFF})
    manifest = p.fetch_set(SPEC, tmp_path / "staged")
    assert [record.path for record in manifest.files] == list(MEMBERS)
    assert manifest.annotation_origin == "none"


def test_fetch_refuses_an_assembly_whose_ncbi_gff_holds_a_gene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One gene row means NCBI annotates the assembly, so it is not FASTA only."""
    _serve(monkeypatch, {**MEMBERS, f"{SPEC.stem}_genomic.gff.gz": GENE_GFF})
    with pytest.raises(RuntimeError, match=r"holds gene models \{'gene': 1\}"):
        p.fetch_set(SPEC, tmp_path / "staged")


def test_lift_writes_a_labeled_gff_and_a_record_with_the_measured_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """G1 placed and intact, G2 unplaced; hashes are those of the staged files."""
    staged, root = _lifted(tmp_path, monkeypatch)
    record = DerivedAnnotationRecord.model_validate_json(
        (staged / p.DERIVATION_FILE).read_text()
    )
    assert record.released_by_source is False
    assert (record.tool, record.tool_version) == ("Liftoff", "v1.6.3")
    assert (record.aligner, record.aligner_version) == ("minimap2", "2.31-r1302")
    assert record.slurm_job_id == "4242"
    assert record.environment == {"PYTHONHASHSEED": "0"}
    assert record.source_assembly_set == SGD_S288C_R64
    assert record.source_annotation_sha256 == sha256_file(
        Path(resolve(SGD_S288C_R64, p.SGD_GFF, data_root=root))
    )
    assert record.target_sequence_sha256 == hashlib.sha256(FASTA).hexdigest()
    assert record.output_sha256 == sha256_file(staged / SPEC.derived_gff)
    assert (staged / SPEC.unplaced).read_text().split() == ["G2"]
    assert record.stats.lifted_features == {"gene": 1}
    assert record.stats.unplaced_features == {"gene": 1}
    verified = record.stats.orfs["nuclear_verified"]
    assert (verified.lifted, verified.intact) == (1, 1)
    assert is_derived_gff(staged / SPEC.derived_gff)
    lines = gzip.open(staged / SPEC.derived_gff, "rt").read().splitlines()
    assert f"#!derived-annotation-source-assembly-set {SGD_S288C_R64}" in lines
    assert lines[-1].split("\t")[1] == DERIVED_GFF_SOURCE
    with pytest.raises(RuntimeError, match="a derivation is never remade in place"):
        p.lift(
            SPEC,
            staged,
            tmp_path / "work2",
            liftoff=tmp_path / "liftoff",
            minimap2=tmp_path / "minimap2",
            threads=1,
            data_root=root,
        )


def test_the_deposit_marks_the_set_derived_and_never_annotated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Four members; the GFF's role is derived_annotation and the record travels."""
    staged, root = _lifted(tmp_path, monkeypatch)
    manifest = p.derived_manifest(SPEC, staged)
    assert {record.path: record.role for record in manifest.files} == {
        SPEC.fasta: ROLE_SEQUENCE,
        f"{SPEC.stem}_assembly_report.txt": ROLE_INDEX,
        SPEC.derived_gff: ROLE_DERIVED_ANNOTATION,
        SPEC.unplaced: ROLE_DERIVED_ANNOTATION_REPORT,
    }
    assert manifest.annotation_origin == "derived"
    assert ROLE_ANNOTATION not in {record.role for record in manifest.files}
    derived = manifest.record(SPEC.derived_gff)
    assert derived.retrieval is None
    assert derived.processing is not None
    assert derived.processing.version == "v1.6.3"
    assert derived.processing.input_sha256 == [
        manifest.derived_annotations[0].source_annotation_sha256,
        hashlib.sha256(FASTA).hexdigest(),
    ]
    deposit(manifest, staged, root)
    loaded = load_genome_manifest(SPEC.assembly_set, root)
    assert loaded.annotation_origin == "derived"
    assert loaded.derived_annotations[0].warning.startswith("NOT A RELEASED ANNOTATION")
    path = Path(resolve(SPEC.assembly_set, SPEC.derived_gff, data_root=root))
    assert read_gene_models(path)["G1"].cds == ((3, 14),)


def test_a_manifest_cannot_hold_a_derived_gff_without_its_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dropping the record, or relabeling the GFF as released, fails validation."""
    staged, _ = _lifted(tmp_path, monkeypatch)
    manifest = p.derived_manifest(SPEC, staged)
    payload = manifest.model_dump()
    with pytest.raises(ValidationError, match="do not match the derivation records"):
        GenomeManifest.model_validate({**payload, "derived_annotations": []})
    relabeled = [
        {**record, "role": ROLE_ANNOTATION}
        if record["path"] == SPEC.derived_gff
        else record
        for record in payload["files"]
    ]
    with pytest.raises(ValidationError, match="do not match the derivation records"):
        GenomeManifest.model_validate({**payload, "files": relabeled})
    tampered = dict(payload["derived_annotations"][0], output_sha256="0" * 64)
    with pytest.raises(ValidationError, match="the file list does not agree"):
        GenomeManifest.model_validate({**payload, "derived_annotations": [tampered]})


def test_a_manifest_without_derived_files_serializes_without_the_field() -> None:
    """Manifests written before the field existed keep their bytes."""
    manifest = GenomeManifest(
        assembly_set="x",
        organism="o",
        strain_or_population="s",
        source="src",
        release="r",
        provenance_complete=True,
        created_at="2026-12-08",
    )
    assert "derived_annotations" not in manifest.model_dump_json()
    assert manifest.annotation_origin == "none"
