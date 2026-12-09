# experiments/database/scripts/derived_annotation_liftover.py
# [[experiments.database.scripts.derived_annotation_liftover]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/derived_annotation_liftover.py

"""Measure a derived annotation: S288C R64-4-1 gene models lifted onto another assembly.

Four subcommands, each writing under ``experiments/database/results/``:

``validate``  The error rate of the method, measured where it can be checked. The SGD
              annotation is lifted by Liftoff onto assemblies of the genomes tier that
              ALREADY carry their own annotation (Yue 2017 SK1, Y12 and DBVPG6765, the
              Duke YJM981), and onto S288C itself as a control, with Liftoff's
              defaults and again with ``-polish``. Each lift is counted (features
              placed and unplaced, intact open reading frames, protein identity to
              S288C) and compared, gene by gene, with the target's own annotation. One
              target is lifted twice to test that the output is byte-reproducible.
``hosts``     Collect the ``derivation.json`` that
              ``scripts/provision_yeast_derived_annotation.py lift`` wrote for each
              FASTA-only host into one table.
``search``    Ask NCBI E-utilities whether a strain name has an assembly or a
              BioSample, and record the counts and the record titles.
``table``     Print the Markdown tables of the note from the result files.

``validate`` runs under slurm (``derived_annotation_liftover.slurm``, CPU only).
Liftoff and minimap2 are given by absolute path; they live in their own conda
environment (``torchcell-liftoff``), pinned in ``derived_annotation_liftoff_env.txt``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from scripts.provision_yeast_derived_annotation import DERIVATION_FILE, SGD_GFF, SPECS
from torchcell.literature.manifest import sha256_file
from torchcell.sequence.genome.derived_annotation import (
    SGD_MITO_SEQID,
    CoordinateAgreement,
    DerivedAnnotationRecord,
    GeneModel,
    LiftoverStats,
    coordinate_agreement,
    intact_orf_ids,
    lift_sgd_annotation,
    liftover_stats,
    native_by_s288c_name,
    ncbi_s288c_name,
    read_gene_models,
    read_sequences,
    split_gff_with_fasta,
    write_derived_gff,
    yue2017_s288c_name,
)
from torchcell.sequence.genome.registry import (
    SCEREVISIAE_DBVPG6765_YUE2017,
    SCEREVISIAE_SK1_YUE2017,
    SCEREVISIAE_Y12_YUE2017,
    SCEREVISIAE_YJM981,
    SGD_S288C_R64,
    resolve,
)

RESULTS = Path(__file__).resolve().parents[1] / "results"
VALIDATION_JSON = RESULTS / "derived_annotation_validation.json"
VALIDATION_CSV = RESULTS / "derived_annotation_validation.csv"
HOSTS_JSON = RESULTS / "derived_annotation_hosts.json"
HOSTS_CSV = RESULTS / "derived_annotation_hosts.csv"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
CONTROL = "S288C_R64_control"


class ValidationTarget(BaseModel):
    """An annotated assembly of the tier that the SGD annotation is lifted onto."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    assembly_set: str
    fastas: tuple[str, ...]
    gffs: tuple[str, ...]
    naming: str = Field(description="How the native annotation states an S288C name.")


TARGETS: tuple[ValidationTarget, ...] = (
    *(
        ValidationTarget(
            label=f"{strain} (Yue 2017)",
            assembly_set=assembly_set,
            fastas=(f"{strain}.genome.fa.gz", f"{strain}.mt.genome.fa.gz"),
            gffs=(f"{strain}.all_feature.gff.gz", f"{strain}.mt.all_feature.gff.gz"),
            naming="yue2017",
        )
        for strain, assembly_set in (
            ("SK1", SCEREVISIAE_SK1_YUE2017),
            ("Y12", SCEREVISIAE_Y12_YUE2017),
            ("DBVPG6765", SCEREVISIAE_DBVPG6765_YUE2017),
        )
    ),
    ValidationTarget(
        label="YJM981 (NCBI, Duke)",
        assembly_set=SCEREVISIAE_YJM981,
        fastas=("GCA_000976515.2_Sc_YJM981_v1_genomic.fna.gz",),
        gffs=("GCA_000976515.2_Sc_YJM981_v1_genomic.gff.gz",),
        naming="ncbi_duke",
    ),
)
NAMERS: dict[str, Callable[[GeneModel], str | None]] = {
    "yue2017": yue2017_s288c_name,
    "ncbi_duke": ncbi_s288c_name,
    "reference": lambda model: model.gene_id,
}


class ValidationEntry(BaseModel):
    """One lift onto one annotated target, counted and compared with its annotation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    assembly_set: str
    arm: str = Field(description='"default" or "polish".')
    naming: str
    target_sha256: dict[str, str]
    native_annotation_sha256: dict[str, str]
    arguments: list[str]
    wall_seconds: float
    stats: LiftoverStats
    agreement: CoordinateAgreement


class ValidationReport(BaseModel):
    """Every validation lift of one slurm job."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    script: str = "experiments/database/scripts/derived_annotation_liftover.py"
    slurm_job_id: str
    created_at: str
    tool_version: str
    aligner_version: str
    source_assembly_set: str
    source_annotation: str
    source_annotation_sha256: str
    reproducible: bool = Field(
        description="Two default lifts onto the first target, both under hash seed "
        "0, gave byte-identical labeled GFFs."
    )
    reproducibility_sha256: dict[str, str] = Field(
        description="Labeled GFF of the first target by run: default and repeat "
        "(seed 0), seed1, seed2."
    )
    seed_sensitive_genes: list[str] = Field(
        description="Gene-level features of the first target whose placement "
        "(sequence, start, end, strand) differs among hash seeds 0, 1 and 2."
    )
    entries: list[ValidationEntry]


class HostsReport(BaseModel):
    """The derivation record of every FASTA-only host, keyed by assembly set."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    script: str = "scripts/provision_yeast_derived_annotation.py lift"
    created_at: str
    hosts: dict[str, DerivedAnnotationRecord]


class StrainSearch(BaseModel):
    """What NCBI E-utilities returned for one strain name in one database."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    database: str
    term: str
    url: str
    count: int
    ids: list[str]
    titles: list[str]


class StrainSearchReport(BaseModel):
    """An NCBI assembly and BioSample search for one strain name."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    strain: str
    queried_at: str
    searches: list[StrainSearch]


# --------------------------------------------------------------------------- #
# validate
# --------------------------------------------------------------------------- #
def _native(paths: list[Path]) -> dict[str, GeneModel]:
    models: dict[str, GeneModel] = {}
    for path in paths:
        for gene_id, model in read_gene_models(path, ("gene",)).items():
            if gene_id in models:
                raise ValueError(f"{path}: gene {gene_id} repeats across members")
            models[gene_id] = model
    return models


def _entry(
    *,
    label: str,
    assembly_set: str,
    naming: str,
    fastas: list[Path],
    native_gffs: list[Path],
    sgd_gff: Path,
    work: Path,
    liftoff: Path,
    minimap2: Path,
    threads: int,
    polish: bool,
) -> tuple[ValidationEntry, str, str]:
    """Lift onto one target and measure it; also return the two tool versions."""
    started = time.monotonic()
    result = lift_sgd_annotation(
        sgd_gff=sgd_gff,
        target_fastas=fastas,
        work=work,
        liftoff=liftoff,
        minimap2=minimap2,
        threads=threads,
        polish=polish,
    )
    wall = time.monotonic() - started
    reference = read_gene_models(result.reference_gff)
    lifted = read_gene_models(result.output)
    target_sequences = read_sequences(result.target_fasta)
    stats = liftover_stats(
        reference, read_sequences(result.reference_fasta), lifted, target_sequences
    )
    mito_ids = {g for g, m in reference.items() if m.seqid == SGD_MITO_SEQID}
    named, ambiguous = native_by_s288c_name(_native(native_gffs), NAMERS[naming])
    agreement = coordinate_agreement(
        lifted, named, ambiguous, intact_orf_ids(lifted, target_sequences, mito_ids)
    )
    entry = ValidationEntry(
        label=label,
        assembly_set=assembly_set,
        arm="polish" if polish else "default",
        naming=naming,
        target_sha256={path.name: sha256_file(path) for path in fastas},
        native_annotation_sha256={p.name: sha256_file(p) for p in native_gffs},
        arguments=result.arguments,
        wall_seconds=round(wall, 1),
        stats=stats,
        agreement=agreement,
    )
    return entry, result.tool_version, result.aligner_version


def validate(args: argparse.Namespace) -> int:
    """Run every validation lift and write the report and its flat table."""
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=False)
    sgd_gff = Path(resolve(SGD_S288C_R64, SGD_GFF, data_root=args.data_root))
    liftoff, minimap2 = Path(args.liftoff), Path(args.minimap2)
    control = work / "control_source"
    control.mkdir()
    split_gff_with_fasta(sgd_gff, control / "S288C.gff", control / "S288C.fa")

    def tier(target: ValidationTarget, names: tuple[str, ...]) -> list[Path]:
        return [
            Path(resolve(target.assembly_set, name, data_root=args.data_root))
            for name in names
        ]

    entries: list[ValidationEntry] = []
    tool = aligner = ""
    for polish in (False, True):
        arm = "polish" if polish else "default"
        runs = [
            (
                "S288C R64 onto itself (control)",
                SGD_S288C_R64,
                "reference",
                [control / "S288C.fa"],
                [control / "S288C.gff"],
                work / f"{CONTROL}_{arm}",
            ),
            *(
                (
                    target.label,
                    target.assembly_set,
                    target.naming,
                    tier(target, target.fastas),
                    tier(target, target.gffs),
                    work / f"{target.assembly_set}_{arm}",
                )
                for target in TARGETS
            ),
        ]
        for label, assembly_set, naming, fastas, native_gffs, run_dir in runs:
            entry, tool, aligner = _entry(
                label=label,
                assembly_set=assembly_set,
                naming=naming,
                fastas=fastas,
                native_gffs=native_gffs,
                sgd_gff=sgd_gff,
                work=run_dir,
                liftoff=liftoff,
                minimap2=minimap2,
                threads=args.threads,
                polish=polish,
            )
            entries.append(entry)
            print(f"{label} {arm}: {entry.agreement.model_dump_json()}", flush=True)
    # Reproducibility: lift the first target again under the same hash seed and
    # compare the labeled bytes; then under two other seeds, and list the genes whose
    # placement depends on the seed.
    first = TARGETS[0]
    placements: dict[str, dict[str, tuple[str, int, int, str]]] = {}
    digests: dict[str, str] = {}
    for run, seed in (("default", 0), ("repeat", 0), ("seed1", 1), ("seed2", 2)):
        run_dir = work / f"{first.assembly_set}_{run}"
        if run != "default":
            lift_sgd_annotation(
                sgd_gff=sgd_gff,
                target_fastas=tier(first, first.fastas),
                work=run_dir,
                liftoff=liftoff,
                minimap2=minimap2,
                threads=args.threads,
                hash_seed=seed,
            )
        labeled = work / f"reproducibility_{run}.gff3.gz"
        write_derived_gff(run_dir / "lifted.gff", labeled, {"method": "liftover"})
        digests[run] = sha256_file(labeled)
        placements[run] = {
            gene_id: (model.seqid, model.start, model.end, model.strand)
            for gene_id, model in read_gene_models(run_dir / "lifted.gff").items()
        }
    seed_sensitive = sorted(
        gene_id
        for gene_id in set().union(*placements.values())
        if len({placements[run].get(gene_id) for run in placements}) > 1
    )
    report = ValidationReport(
        slurm_job_id=os.environ.get("SLURM_JOB_ID", "none"),
        created_at=datetime.now(UTC).isoformat(),
        tool_version=tool,
        aligner_version=aligner,
        source_assembly_set=SGD_S288C_R64,
        source_annotation=SGD_GFF,
        source_annotation_sha256=sha256_file(sgd_gff),
        reproducible=digests["default"] == digests["repeat"],
        reproducibility_sha256=digests,
        seed_sensitive_genes=seed_sensitive,
        entries=entries,
    )
    Path(args.out).write_text(report.model_dump_json(indent=2) + "\n")
    _write_csv(
        Path(args.out).with_suffix(".csv"),
        [
            {
                "target": e.label,
                "arm": e.arm,
                **_stats_row(e.stats),
                **_agreement_row(e.agreement),
            }
            for e in entries
        ],
    )
    print(f"reproducible: {report.reproducible}; wrote {args.out}")
    return 0


def _stats_row(stats: LiftoverStats) -> dict[str, object]:
    row: dict[str, object] = {
        "target_sequences": stats.target_sequences,
        "target_base_pairs": stats.target_base_pairs,
        "features_reference": sum(stats.reference_features.values()),
        "features_lifted": sum(stats.lifted_features.values()),
        "features_unplaced": sum(stats.unplaced_features.values()),
        "partial_mapping": stats.partial_mapping,
        "low_identity": stats.low_identity,
    }
    for stratum, orfs in stats.orfs.items():
        for key in (
            "reference_intact",
            "lifted",
            "unplaced",
            "intact",
            "protein_identical",
            "protein_identity_ge_99",
            "protein_identity_ge_95",
            "protein_identity_median",
        ):
            row[f"{stratum}.{key}"] = getattr(orfs, key)
    return row


def _agreement_row(agreement: CoordinateAgreement) -> dict[str, object]:
    row = agreement.model_dump()
    row["lifted_only"] = sum(agreement.lifted_only.values())
    return {f"native.{key}": value for key, value in row.items()}


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------------- #
# hosts
# --------------------------------------------------------------------------- #
def hosts(args: argparse.Namespace) -> int:
    """Collect every host's ``derivation.json`` into one report and one table."""
    records = {
        name: DerivedAnnotationRecord.model_validate_json(
            (Path(args.refetch_dir) / name / DERIVATION_FILE).read_text()
        )
        for name in SPECS
    }
    report = HostsReport(created_at=datetime.now(UTC).isoformat(), hosts=records)
    Path(args.out).write_text(report.model_dump_json(indent=2) + "\n")
    _write_csv(
        Path(args.out).with_suffix(".csv"),
        [
            {
                "assembly_set": name,
                "strain": SPECS[name].strain,
                "accession": SPECS[name].accession,
                "slurm_job_id": record.slurm_job_id,
                **_stats_row(record.stats),
                "derived_gff_sha256": record.output_sha256,
            }
            for name, record in records.items()
        ],
    )
    print(f"{len(records)} host(s); wrote {args.out}")
    return 0


# --------------------------------------------------------------------------- #
# search
# --------------------------------------------------------------------------- #
def _get_json(url: str) -> dict[str, object]:
    request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(request, timeout=60) as response:
        payload: dict[str, object] = json.loads(response.read())
    time.sleep(0.5)
    return payload


def search(args: argparse.Namespace) -> int:
    """Search NCBI assembly and BioSample for a strain name within S. cerevisiae."""
    term = f'"{args.strain}"[All Fields] AND "Saccharomyces cerevisiae"[Organism]'
    searches: list[StrainSearch] = []
    for database in ("assembly", "biosample"):
        query = urllib.parse.urlencode(
            {"db": database, "term": term, "retmode": "json", "retmax": 200}
        )
        url = f"{EUTILS}/esearch.fcgi?{query}"
        found = _get_json(url)["esearchresult"]
        ids: list[str] = list(found["idlist"])  # type: ignore[index]
        titles: list[str] = []
        if ids:
            summary_query = urllib.parse.urlencode(
                {"db": database, "id": ",".join(ids), "retmode": "json"}
            )
            result = _get_json(f"{EUTILS}/esummary.fcgi?{summary_query}")["result"]
            for uid in ids:
                item = result[uid]  # type: ignore[index]
                titles.append(
                    f"{item.get('accession', uid)}: "
                    f"{item.get('title') or item.get('assemblyname')}"
                )
        searches.append(
            StrainSearch(
                database=database,
                term=term,
                url=url,
                count=int(found["count"]),  # type: ignore[index]
                ids=ids,
                titles=titles,
            )
        )
        print(f"{args.strain} in {database}: {searches[-1].count}")
    report = StrainSearchReport(
        strain=args.strain, queried_at=datetime.now(UTC).isoformat(), searches=searches
    )
    Path(args.out).write_text(report.model_dump_json(indent=2) + "\n")
    return 0


# --------------------------------------------------------------------------- #
# table
# --------------------------------------------------------------------------- #
def _fraction(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "0 / 0"
    return f"{numerator:,} / {denominator:,} ({100 * numerator / denominator:.1f}%)"


def _orf_cells(stats: LiftoverStats, stratum: str) -> list[str]:
    orfs = stats.orfs[stratum]
    return [
        _fraction(orfs.lifted, orfs.reference_intact),
        _fraction(orfs.intact, orfs.lifted),
    ]


def _markdown(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def table(args: argparse.Namespace) -> int:
    """Print the note's Markdown tables from the two result files."""
    report = ValidationReport.model_validate_json(Path(args.validation).read_text())
    print(
        f"Validation, job {report.slurm_job_id}, Liftoff {report.tool_version}, "
        f"minimap2 {report.aligner_version}; reproducible under one hash seed: "
        f"{report.reproducible}; seed-sensitive genes ({len(report.seed_sensitive_genes)}): "
        f"{', '.join(report.seed_sensitive_genes)}\n"
    )
    print(
        _markdown(
            [
                "Target",
                "Arm",
                "Features lifted",
                "Unplaced",
                "Verified ORFs lifted",
                "Verified intact",
                "All nuclear ORFs lifted",
                "All nuclear intact",
                "Mito ORFs intact",
            ],
            [
                [
                    e.label,
                    e.arm,
                    _fraction(
                        sum(e.stats.lifted_features.values()),
                        sum(e.stats.reference_features.values()),
                    ),
                    f"{sum(e.stats.unplaced_features.values()):,}",
                    *_orf_cells(e.stats, "nuclear_verified"),
                    *_orf_cells(e.stats, "nuclear_all"),
                    _orf_cells(e.stats, "mitochondrial")[1],
                ]
                for e in report.entries
            ],
        )
    )
    print()
    print(
        _markdown(
            [
                "Target",
                "Arm",
                "Genes both have (n)",
                "Exact CDS",
                "Same span",
                "Same stop only",
                "Other overlap",
                "Different locus",
                "Exact, given lifted ORF intact",
                "Native only",
                "Lifted only (Verified)",
            ],
            [
                [
                    e.label,
                    e.arm,
                    f"{e.agreement.both:,}",
                    _fraction(e.agreement.exact_cds, e.agreement.both),
                    f"{e.agreement.same_span:,}",
                    f"{e.agreement.same_stop:,}",
                    f"{e.agreement.overlap_other:,}",
                    f"{e.agreement.different_locus:,}",
                    _fraction(
                        e.agreement.exact_cds_lifted_intact,
                        e.agreement.both_lifted_intact,
                    ),
                    f"{e.agreement.native_only:,}",
                    f"{sum(e.agreement.lifted_only.values()):,} "
                    f"({e.agreement.lifted_only.get('Verified', 0):,})",
                ]
                for e in report.entries
            ],
        )
    )
    print()
    print(
        _markdown(
            [
                "Target",
                "Arm",
                "Protein identical to S288C",
                "Identity >= 0.99",
                "Identity >= 0.95",
                "Median identity",
            ],
            [
                [
                    e.label,
                    e.arm,
                    _fraction(orfs.protein_identical, orfs.lifted),
                    _fraction(orfs.protein_identity_ge_99, orfs.lifted),
                    _fraction(orfs.protein_identity_ge_95, orfs.lifted),
                    f"{orfs.protein_identity_median:.4f}",
                ]
                for e in report.entries
                for orfs in (e.stats.orfs["nuclear_verified"],)
            ],
        )
    )
    if args.hosts:
        hosts_report = HostsReport.model_validate_json(Path(args.hosts).read_text())
        jobs = sorted({r.slurm_job_id for r in hosts_report.hosts.values()})
        print(f"\nHosts, job(s) {', '.join(jobs)}\n")
        print(
            _markdown(
                [
                    "Strain",
                    "Accession",
                    "Sequences",
                    "Mb",
                    "Features lifted",
                    "Unplaced",
                    "Verified ORFs lifted",
                    "Verified intact",
                    "All nuclear ORFs lifted",
                    "All nuclear intact",
                    "Verified identity >= 0.99",
                    "Mito ORFs lifted",
                ],
                [
                    [
                        SPECS[name].strain,
                        SPECS[name].accession,
                        f"{r.stats.target_sequences:,}",
                        f"{r.stats.target_base_pairs / 1e6:.2f}",
                        _fraction(
                            sum(r.stats.lifted_features.values()),
                            sum(r.stats.reference_features.values()),
                        ),
                        f"{sum(r.stats.unplaced_features.values()):,}",
                        *_orf_cells(r.stats, "nuclear_verified"),
                        *_orf_cells(r.stats, "nuclear_all"),
                        _fraction(
                            r.stats.orfs["nuclear_verified"].protein_identity_ge_99,
                            r.stats.orfs["nuclear_verified"].lifted,
                        ),
                        _orf_cells(r.stats, "mitochondrial")[0],
                    ]
                    for name, r in hosts_report.hosts.items()
                ],
            )
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Dispatch one subcommand."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("validate")
    run.add_argument(
        "--work-dir", required=True, help="a directory that does not exist"
    )
    run.add_argument("--liftoff", required=True)
    run.add_argument("--minimap2", required=True)
    run.add_argument("--threads", type=int, default=1)
    run.add_argument("--data-root")
    run.add_argument("--out", default=str(VALIDATION_JSON))
    run.set_defaults(func=validate)
    collect = commands.add_parser("hosts")
    collect.add_argument("--refetch-dir", required=True)
    collect.add_argument("--out", default=str(HOSTS_JSON))
    collect.set_defaults(func=hosts)
    find = commands.add_parser("search")
    find.add_argument("--strain", required=True)
    find.add_argument("--out", required=True)
    find.set_defaults(func=search)
    show = commands.add_parser("table")
    show.add_argument("--validation", default=str(VALIDATION_JSON))
    show.add_argument("--hosts")
    show.set_defaults(func=table)
    args = parser.parse_args(argv)
    result: int = args.func(args)
    return result


if __name__ == "__main__":
    sys.exit(main())
