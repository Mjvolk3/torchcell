# scripts/provision_yeast_derived_annotation.py
# [[scripts.provision_yeast_derived_annotation]]
# https://github.com/Mjvolk3/torchcell/tree/main/scripts/provision_yeast_derived_annotation.py

"""Deposit FASTA-only yeast assemblies with a DERIVED annotation lifted from S288C.

For a yeast host whose public assembly NCBI releases without an annotation. The set
holds the NCBI sequence and assembly report (md5-checked against the assembly
directory's own ``md5checksums.txt``, as ``scripts/provision_yeast_genomes.py`` does)
and two files we made: the SGD R64-4-1 gene-level features lifted onto the assembly by
Liftoff, and the list of features Liftoff could not place.

A derived annotation is not a released one, and the deposit keeps the two apart in
three places: the GFF member's role is ``derived_annotation`` (never ``annotation``),
the manifest's ``derived_annotations`` record carries the method, tool versions,
arguments, source annotation with its sha256 and the measured statistics, and the GFF
itself opens with a ``#!derived-annotation`` header. No set deposited here is added to
``torchcell.candidates.gates.ANNOTATED_ASSEMBLY_SETS`` and no host token points at one:
whether a derived annotation admits a host is the owner's decision. The method's
measured error rate is in ``[[experiments.database.scripts.derived_annotation_liftover]]``.

Three stages, each halting the run before anything reaches the tier:

  ``fetch``    every member and the directory's ``md5checksums.txt`` into
               ``--refetch-dir/<assembly_set>/``, each checked against the published
               md5; a listing that names a ``_genomic.gff.gz`` stops the run, because
               the assembly is then not FASTA only and belongs in
               ``scripts/provision_yeast_genomes.py``.
  ``lift``     (slurm; ``experiments/database/scripts/derived_annotation_liftover.slurm``)
               Liftoff in a new directory under ``--work-dir``, then the labeled GFF,
               the unplaced list and ``derivation.json`` written beside the fetch.
  ``deposit``  one ``GenomeManifest`` with the derivation record; ``--dry-run`` prints
               it and stops; otherwise ``copy2`` into the set directory (an existing
               file stops the run), ``deposit_assembly_set`` and ``verify_assembly_set``.

Usage::

    PYTHONPATH=$WT python scripts/provision_yeast_derived_annotation.py fetch \
        --refetch-dir $R
    sbatch --export=ALL,TORCHCELL_SRC=$WT,MODE=hosts,REFETCH_DIR=$R \
        experiments/database/scripts/derived_annotation_liftover.slurm
    PYTHONPATH=$WT python scripts/provision_yeast_derived_annotation.py deposit \
        --refetch-dir $R --dry-run
    PYTHONPATH=$WT python scripts/provision_yeast_derived_annotation.py deposit \
        --refetch-dir $R
"""

from __future__ import annotations

import argparse
import os
import os.path as osp
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

from scripts.provision_yeast_genomes import (
    MD5_LISTING,
    YeastAssemblySpec,
    build_manifest,
    deposit,
    fetch,
    gff_type_counts,
    md5_file,
    published_md5s,
)
from torchcell.literature.manifest import ArtifactRecord, ProcessingRecord, sha256_file
from torchcell.sequence.genome.derived_annotation import (
    SGD_GENE_LEVEL_TYPES,
    DerivedAnnotationRecord,
    is_derived_gff,
    lift_sgd_annotation,
    liftover_stats,
    read_gene_models,
    read_sequences,
    write_derived_gff,
)
from torchcell.sequence.genome.registry import (
    ROLE_DERIVED_ANNOTATION,
    ROLE_DERIVED_ANNOTATION_REPORT,
    ROLE_INDEX,
    ROLE_SEQUENCE,
    SCEREVISIAE_DERIVED_ANNOTATION_SETS,
    SGD_S288C_R64,
    GenomeManifest,
    load_genome_manifest,
    resolve,
)

SGD_GFF = "saccharomyces_cerevisiae_R64-4-1_20230830.gff"
DERIVATION_FILE = "derivation.json"
PROCESSOR = "scripts.provision_yeast_derived_annotation.lift"
VALIDATION = (
    "experiments/database/results/derived_annotation_validation.json "
    "([[experiments.database.scripts.derived_annotation_liftover]])"
)


class FastaOnlyAssemblySpec(YeastAssemblySpec):
    """An NCBI assembly released without annotation: the sequence and its report."""

    @property
    def members(self) -> dict[str, str]:
        """Member file name to its role in the set."""
        return {
            f"{self.stem}_genomic.fna.gz": ROLE_SEQUENCE,
            f"{self.stem}_assembly_report.txt": ROLE_INDEX,
        }

    @property
    def fasta(self) -> str:
        """The genome FASTA member."""
        return f"{self.stem}_genomic.fna.gz"

    @property
    def derived_gff(self) -> str:
        """The derived GFF member; the name says what it is and where it came from."""
        return f"{self.stem}_genomic.DERIVED_liftoff_from_{SGD_S288C_R64}.gff3.gz"

    @property
    def unplaced(self) -> str:
        """The member listing the reference features Liftoff did not place."""
        return f"{self.stem}_genomic.DERIVED_liftoff_unplaced_features.txt"


def _spec(
    strain: str, accession: str, assembly_name: str, submitter: str, level: str
) -> FastaOnlyAssemblySpec:
    """One FASTA-only assembly; the set id is ``scerevisiae_<strain>_<assembly>``."""
    return FastaOnlyAssemblySpec(
        assembly_set=f"scerevisiae_{strain.replace(' ', '')}_{assembly_name}",
        organism="Saccharomyces cerevisiae",
        strain=strain,
        source=f"NCBI GenBank ({assembly_name})",
        release=accession,
        accession=accession,
        assembly_name=assembly_name,
        notes=(
            f"NCBI GenBank assembly {accession} ({assembly_name}), submitted by "
            f"{submitter}, assembly level {level} (NCBI Datasets report, 2026-12-08). "
            "NCBI releases the sequence and NO gene annotation for this assembly: its "
            "md5checksums.txt names no _genomic.gff.gz, or names one that holds only "
            "region rows (checked at fetch). The only gene models in this "
            "set are a DERIVED annotation, the SGD S288C R64-4-1 gene-level features "
            "lifted onto the assembly by Liftoff (see derived_annotations). They are "
            "not a released annotation, the set is not in "
            "torchcell.candidates.gates.ANNOTATED_ASSEMBLY_SETS, and no host token "
            "resolves to it; admitting a host on a derived annotation is the owner's "
            "open decision. No GO file."
        ),
    )


#: The strain is NCBI's own ``strain`` value, verbatim, except "L1374", which NCBI
#: writes "L_1374" and the Sardi 2018 row writes "L1374" (kept as the row writes it).
SPECS: dict[str, FastaOnlyAssemblySpec] = {
    spec.assembly_set: spec
    for spec in (
        _spec(
            "W303",
            "GCA_002163515.1",
            "ASM216351v1",
            "Princeton University",
            "Chromosome",
        ),
        _spec(
            "W303",
            "GCA_000292815.1",
            "ASM29281v1",
            "Max Planck Institute Molecular Genetics",
            "Chromosome",
        ),
        _spec(
            "YPH499",
            "GCA_026000965.1",
            "ScYPH499_1.0",
            "Ohta Lab, The University of Tokyo",
            "Chromosome",
        ),
        _spec(
            "YPH499", "GCA_000766375.2", "ASM76637v2", "Stanford University", "Scaffold"
        ),
        _spec(
            "YPS606",
            "GCA_022695695.1",
            "ASM2269569v1",
            "University of California, Irvine",
            "Chromosome",
        ),
        _spec(
            "BC187",
            "GCA_025727225.1",
            "ASM2572722v1",
            "University of California, Irvine",
            "Chromosome",
        ),
        _spec(
            "DBVPG1373",
            "GCA_019394655.1",
            "ASM1939465v1",
            "The University of Hong Kong",
            "Contig",
        ),
        _spec(
            "Ethanol Red",
            "GCA_029255905.1",
            "ASM2925590v1",
            "Padova University",
            "Scaffold",
        ),
        _spec(
            "FL100", "GCA_000766515.2", "ASM76651v2", "Stanford University", "Scaffold"
        ),
        _spec(
            "L1374",
            "GCA_025727185.1",
            "ASM2572718v1",
            "University of California, Irvine",
            "Chromosome",
        ),
        _spec(
            "NCYC110",
            "GCA_019394265.1",
            "ASM1939426v1",
            "The University of Hong Kong",
            "Contig",
        ),
        _spec(
            "NCYC361",
            "GCA_947344455.1",
            "NCYC361",
            "Quadram Institute Bioscience",
            "Scaffold",
        ),
        _spec(
            "UWOPS05-217.3",
            "GCA_019393945.1",
            "ASM1939394v1",
            "The University of Hong Kong",
            "Contig",
        ),
        _spec(
            "YS9", "GCA_000766165.2", "ASM76616v2", "Stanford University", "Scaffold"
        ),
    )
}
if tuple(SPECS) != SCEREVISIAE_DERIVED_ANNOTATION_SETS:
    raise RuntimeError("SPECS and the registry's derived-annotation set ids disagree")


#: GFF3 row types that make an NCBI GFF an annotation of genes.
GENE_ROW_TYPES = ("gene", "pseudogene", "mRNA", "CDS", "tRNA", "rRNA", "ncRNA")


def fetch_set(spec: FastaOnlyAssemblySpec, staged: Path) -> GenomeManifest:
    """Fetch and md5-check the NCBI members; refuse an assembly NCBI annotates.

    NCBI writes a ``_genomic.gff.gz`` for some unannotated assemblies that holds only
    ``region`` rows (one per sequence). When the listing names one, it is fetched into
    ``staged/ncbi_gff_check/``, md5-checked and counted: a single gene-model row stops
    the run, because the assembly is then annotated and belongs in
    ``scripts/provision_yeast_genomes.py``. The file is a check and is not deposited.
    """
    manifest = build_manifest(spec, staged)
    listed = published_md5s(staged / MD5_LISTING)
    annotation = f"{spec.stem}_genomic.gff.gz"
    if annotation in listed:
        path = staged / "ncbi_gff_check" / annotation
        fetch(f"{spec.directory_url}/{annotation}", path)
        if md5_file(path) != listed[annotation]:
            raise RuntimeError(f"{annotation}: md5 does not match the published one")
        counts = gff_type_counts(str(path))
        gene_rows = {name: counts[name] for name in GENE_ROW_TYPES if name in counts}
        if gene_rows:
            raise RuntimeError(
                f"{spec.assembly_set}: NCBI's {annotation} holds gene models "
                f"{gene_rows}; the assembly is annotated and belongs in "
                "scripts/provision_yeast_genomes.py"
            )
        print(f"  {annotation}: no gene-model rows, only {counts}")
    return manifest


def lift(
    spec: FastaOnlyAssemblySpec,
    staged: Path,
    work: Path,
    *,
    liftoff: Path,
    minimap2: Path,
    threads: int,
    data_root: str | None,
) -> DerivedAnnotationRecord:
    """Lift the SGD annotation onto one fetched assembly; write the derived members.

    Writes the labeled GFF, the unplaced list and ``derivation.json`` into ``staged``;
    an existing ``derivation.json`` stops the run, since a derivation is made once.
    """
    record_path = staged / DERIVATION_FILE
    if record_path.exists():
        raise RuntimeError(
            f"{record_path} exists; a derivation is never remade in place"
        )
    source = load_genome_manifest(SGD_S288C_R64, data_root).record(SGD_GFF)
    sgd_gff = Path(resolve(SGD_S288C_R64, SGD_GFF, data_root=data_root))
    target = staged / spec.fasta
    target_sha256 = sha256_file(target)
    result = lift_sgd_annotation(
        sgd_gff=sgd_gff,
        target_fastas=[target],
        work=work,
        liftoff=liftoff,
        minimap2=minimap2,
        threads=threads,
    )
    stats = liftover_stats(
        read_gene_models(result.reference_gff),
        read_sequences(result.reference_fasta),
        read_gene_models(result.output),
        read_sequences(result.target_fasta),
    )
    write_derived_gff(
        result.output,
        staged / spec.derived_gff,
        {
            "method": "liftover",
            "tool": f"Liftoff {result.tool_version}",
            "aligner": f"minimap2 {result.aligner_version}",
            "arguments": " ".join(result.arguments),
            "environment": " ".join(
                f"{key}={value}" for key, value in result.environment.items()
            ),
            "source-assembly-set": SGD_S288C_R64,
            "source-annotation": f"{SGD_GFF} sha256={source.sha256}",
            "target-assembly-set": spec.assembly_set,
            "target-sequence": f"{spec.fasta} sha256={target_sha256}",
        },
    )
    shutil.copy2(result.unplaced, staged / spec.unplaced)
    record = DerivedAnnotationRecord(
        tool="Liftoff",
        tool_version=result.tool_version,
        aligner="minimap2",
        aligner_version=result.aligner_version,
        arguments=result.arguments,
        environment=result.environment,
        feature_types=list(SGD_GENE_LEVEL_TYPES),
        source_assembly_set=SGD_S288C_R64,
        source_annotation=SGD_GFF,
        source_annotation_sha256=source.sha256,
        source_sequence=f"the ##FASTA section of {SGD_GFF} (same file, same sha256)",
        target_sequence=spec.fasta,
        target_sequence_sha256=target_sha256,
        output=spec.derived_gff,
        output_sha256=sha256_file(staged / spec.derived_gff),
        unplaced_output=spec.unplaced,
        unplaced_output_sha256=sha256_file(staged / spec.unplaced),
        slurm_job_id=os.environ.get("SLURM_JOB_ID", "none"),
        created_at=datetime.now(UTC).isoformat(),
        stats=stats,
        validation=VALIDATION,
    )
    record_path.write_text(record.model_dump_json(indent=2))
    return record


def derived_manifest(spec: FastaOnlyAssemblySpec, staged: Path) -> GenomeManifest:
    """The set's manifest: the NCBI members plus the derived GFF and its record."""
    base = fetch_set(spec, staged)
    record = DerivedAnnotationRecord.model_validate_json(
        (staged / DERIVATION_FILE).read_text()
    )
    if not is_derived_gff(staged / record.output):
        raise RuntimeError(
            f"{record.output} does not carry the derived-annotation header"
        )
    processing = ProcessingRecord(
        processor=PROCESSOR,
        tool=f"{record.tool} ({record.aligner} {record.aligner_version})",
        version=record.tool_version,
        params={
            "arguments": record.arguments,
            "environment": record.environment,
            "slurm_job_id": record.slurm_job_id,
        },
        input_sha256=[record.source_annotation_sha256, record.target_sequence_sha256],
    )
    derived = [
        ArtifactRecord(
            path=name,
            role=role,
            bytes=(staged / name).stat().st_size,
            sha256=sha256_file(staged / name),
            source=(
                f"derived: {record.tool} {record.tool_version} lift of "
                f"{record.source_assembly_set}/{record.source_annotation} onto "
                f"{record.target_sequence}"
            ),
            processing=processing,
        )
        for name, role in (
            (record.output, ROLE_DERIVED_ANNOTATION),
            (record.unplaced_output, ROLE_DERIVED_ANNOTATION_REPORT),
        )
    ]
    return GenomeManifest(
        **base.model_dump(exclude={"files", "derived_annotations"}),
        files=[*base.files, *derived],
        derived_annotations=[record],
    )


def main(argv: list[str] | None = None) -> int:
    """Run one stage over the named sets (every set by default)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", choices=("fetch", "lift", "deposit"))
    parser.add_argument("--refetch-dir", required=True)
    parser.add_argument("--set", action="append", dest="sets", default=[])
    parser.add_argument("--data-root")
    parser.add_argument("--work-dir", help="lift: parent of each run's new directory")
    parser.add_argument("--liftoff", help="lift: absolute path of the liftoff binary")
    parser.add_argument("--minimap2", help="lift: absolute path of the minimap2 binary")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    names = args.sets or list(SPECS)
    unknown = [name for name in names if name not in SPECS]
    if unknown:
        print(f"unknown set(s): {unknown}; known: {list(SPECS)}", file=sys.stderr)
        return 2
    for name in names:
        spec = SPECS[name]
        staged = Path(args.refetch_dir) / name
        if args.stage == "fetch":
            manifest = fetch_set(spec, staged)
            print(f"{name}: {len(manifest.files)} member(s), every md5 matched NCBI")
            for file_record in manifest.files:
                print(f"  {file_record.path:52} {file_record.sha256}")
        elif args.stage == "lift":
            record = lift(
                spec,
                staged,
                Path(args.work_dir) / name,
                liftoff=Path(args.liftoff),
                minimap2=Path(args.minimap2),
                threads=args.threads,
                data_root=args.data_root,
            )
            nuclear = record.stats.orfs["nuclear_all"]
            print(
                f"{name}: {nuclear.lifted}/{nuclear.reference_intact} nuclear ORFs "
                f"lifted, {nuclear.intact} intact; {record.output_sha256}"
            )
        else:
            manifest = derived_manifest(spec, staged)
            print(
                f"{name}: {len(manifest.files)} member(s), {manifest.annotation_origin}"
            )
            for file_record in manifest.files:
                print(f"  {file_record.role:26} {file_record.path}")
            if args.dry_run:
                print("  --dry-run: nothing deposited")
                continue
            path = deposit(manifest, staged, args.data_root)
            print(f"  deposited and verified: {osp.dirname(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
