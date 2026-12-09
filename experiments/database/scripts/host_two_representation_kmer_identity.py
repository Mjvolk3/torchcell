# experiments/database/scripts/host_two_representation_kmer_identity
# [[experiments.database.scripts.host_two_representation_kmer_identity]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/host_two_representation_kmer_identity
"""Are a Peter 2018 panel member and a deposited assembly the same strain's sequence?

Two host names the genomes tier holds twice: ``SK1`` (Peter 2018 member ``SACE_GAL``,
and the Yue 2017 PacBio assembly) and ``Y12`` (Peter 2018 member ``ACK``, isolate name
``Y12_1b``, and the Yue 2017 PacBio assembly). For each panel member this script
measures how much of its sequence each deposited assembly contains, as a k-mer
containment::

    containment(query, target) = |K(query) & K(target)| / |K(query)|

where ``K`` is the set of distinct canonical 31-mers of the FASTA records, nuclear and
mitochondrial together (a k-mer and its reverse complement are one k-mer; a window
holding a base other than A, C, G, T is skipped). The query is the panel member, a short-read assembly; the targets are the
three Yue 2017 assemblies in the tier and the S288C R64-4-1 reference. A member that is
the target's strain is contained almost entirely; a member of another lineage is not.
Containment is not a variant count: it says how much of the member's sequence is found
unchanged in the target, and nothing about the target's sequence the member lacks.

The script also reads, from each Yue 2017 annotation, the gene models named for the
three loci the Liti-lab stable haploids are marked at (``ho::HygMX``,
``ura3::KanMX``, ``lys2::URA3``): HO (YDL227C), URA3 (YEL021W) and LYS2 (YBR115C),
with chromosome and length. An intact locus is on its S288C chromosome (HO on IV,
URA3 on V, LYS2 on II) at its S288C length (1,761, 804 and 4,179 bp); a marked strain
shows it in what the annotation holds.

Every input is read through the genomes tier with its sha256 verified. The result is
written to ``experiments/database/results/host_two_representation_kmer_identity.json``.

Usage::

    PYTHONPATH=$WT python experiments/database/scripts/host_two_representation_kmer_identity.py
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import os.path as osp
import tarfile
from pathlib import Path

import numpy as np
import numpy.typing as npt
from dotenv import load_dotenv

from torchcell.sequence.genome.registry import PETER2018_1011, SGD_S288C_R64, resolve

K = 31
TARBALL = "1011Assemblies.tar.gz"
#: Panel member (Peter 2018 standardized name) -> its tarball member and the sha256 the
#: tier's derived/<member>/processing.json pins for it.
QUERIES: dict[str, str] = {
    "SACE_GAL": "GENOMES_ASSEMBLED/GAL.re.fa",
    "ACK": "GENOMES_ASSEMBLED/ACK_7.re.fa",
}
#: Target label -> (assembly set, its FASTA files: nuclear, then mitochondrial; the SGD
#: reference FASTA holds both).
TARGETS: dict[str, tuple[str, tuple[str, ...]]] = {
    "SK1_yue2017": (
        "scerevisiae_SK1_yue2017",
        ("SK1.genome.fa.gz", "SK1.mt.genome.fa.gz"),
    ),
    "Y12_yue2017": (
        "scerevisiae_Y12_yue2017",
        ("Y12.genome.fa.gz", "Y12.mt.genome.fa.gz"),
    ),
    "DBVPG6765_yue2017": (
        "scerevisiae_DBVPG6765_yue2017",
        ("DBVPG6765.genome.fa.gz", "DBVPG6765.mt.genome.fa.gz"),
    ),
    "S288C_R64-4-1": (
        SGD_S288C_R64,
        ("S288C_reference_sequence_R64-4-1_20230830.fsa",),
    ),
}
#: Systematic name -> gene, for the three loci the stable haploids are marked at.
MARKER_LOCI: dict[str, str] = {"YDL227C": "HO", "YEL021W": "URA3", "YBR115C": "LYS2"}
#: Yue 2017 set -> its nuclear GFF.
YUE_GFFS: dict[str, tuple[str, str]] = {
    "SK1_yue2017": ("scerevisiae_SK1_yue2017", "SK1.all_feature.gff.gz"),
    "Y12_yue2017": ("scerevisiae_Y12_yue2017", "Y12.all_feature.gff.gz"),
    "DBVPG6765_yue2017": (
        "scerevisiae_DBVPG6765_yue2017",
        "DBVPG6765.all_feature.gff.gz",
    ),
}
_CODE = np.full(256, 4, dtype=np.uint8)
for _i, _base in enumerate(b"ACGT"):
    _CODE[_base] = _i
    _CODE[ord(chr(_base).lower())] = _i


def fasta_records(text: bytes) -> list[bytes]:
    """The sequences of a FASTA, one bytes object per record, headers dropped."""
    records = []
    for block in text.split(b">")[1:]:
        _, _, body = block.partition(b"\n")
        records.append(body.replace(b"\n", b"").replace(b"\r", b""))
    return records


def canonical_kmers(records: list[bytes]) -> npt.NDArray[np.uint64]:
    """Sorted distinct canonical K-mers of the records, 2 bits per base in a uint64."""
    weights = (np.uint64(4) ** np.arange(K - 1, -1, -1, dtype=np.uint64)).astype(
        np.uint64
    )
    found = []
    for record in records:
        codes = _CODE[np.frombuffer(record, dtype=np.uint8)]
        if codes.size < K:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(codes, K)
        for start in range(0, windows.shape[0], 500_000):
            chunk = windows[start : start + 500_000]
            valid = (chunk < 4).all(axis=1)
            chunk = chunk[valid].astype(np.uint64)
            forward = chunk @ weights
            reverse = (np.uint64(3) - chunk[:, ::-1]) @ weights
            found.append(np.minimum(forward, reverse))
    kmers: npt.NDArray[np.uint64] = np.unique(np.concatenate(found))
    return kmers


def read_fasta(path: str) -> bytes:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as handle:
        return handle.read()


def marker_gene_models(gff_path: str) -> list[dict[str, str | int]]:
    """The ``gene`` rows of a Yue 2017 GFF whose Name is one of the marker loci."""
    rows: list[dict[str, str | int]] = []
    with gzip.open(gff_path, "rt") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9 or fields[2] != "gene":
                continue
            attributes = dict(
                item.split("=", 1) for item in fields[8].split(";") if "=" in item
            )
            name = attributes.get("Name", "")
            if name in MARKER_LOCI:
                rows.append(
                    {
                        "systematic_name": name,
                        "gene": MARKER_LOCI[name],
                        "id": attributes["ID"],
                        "chromosome": fields[0],
                        "start": int(fields[3]),
                        "end": int(fields[4]),
                        "strand": fields[6],
                        "length": int(fields[4]) - int(fields[3]) + 1,
                    }
                )
    return rows


def main() -> None:
    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    experiment_root = os.environ["EXPERIMENT_ROOT"]

    markers = {
        label: marker_gene_models(
            str(resolve(assembly_set, gff, verify=True, data_root=data_root))
        )
        for label, (assembly_set, gff) in YUE_GFFS.items()
    }

    targets = {}
    target_meta = {}
    for label, (assembly_set, members) in TARGETS.items():
        records = []
        for member in members:
            path = resolve(assembly_set, member, verify=True, data_root=data_root)
            records.extend(fasta_records(read_fasta(str(path))))
        targets[label] = canonical_kmers(records)
        target_meta[label] = {
            "assembly_set": assembly_set,
            "files": list(members),
            "sequences": len(records),
            "bases": int(sum(len(r) for r in records)),
            "distinct_canonical_kmers": int(targets[label].size),
        }

    tarball = resolve(PETER2018_1011, TARBALL, verify=True, data_root=data_root)
    wanted = {member: name for name, member in QUERIES.items()}
    queries = {}
    with tarfile.open(tarball, "r:gz") as archive:
        for entry in archive:
            if entry.name in wanted:
                extracted = archive.extractfile(entry)
                if extracted is None:
                    raise ValueError(f"{entry.name} is not a regular file")
                queries[wanted[entry.name]] = extracted.read()
            if len(queries) == len(wanted):
                break

    results = []
    query_meta = {}
    for name, text in queries.items():
        pinned = json.loads(
            (
                Path(data_root)
                / "torchcell-genomes"
                / PETER2018_1011
                / "derived"
                / name
                / "processing.json"
            ).read_text()
        )["assembly_member_sha256"]
        measured = hashlib.sha256(text).hexdigest()
        if measured != pinned:
            raise ValueError(f"{name}: member sha256 {measured} is not the pinned one")
        records = fasta_records(text)
        kmers = canonical_kmers(records)
        query_meta[name] = {
            "tarball_member": QUERIES[name],
            "sha256": measured,
            "sequences": len(records),
            "bases": int(sum(len(r) for r in records)),
            "distinct_canonical_kmers": int(kmers.size),
        }
        for label, target in targets.items():
            shared = int(np.isin(kmers, target, assume_unique=True).sum())
            results.append(
                {
                    "query": name,
                    "target": label,
                    "query_kmers": int(kmers.size),
                    "shared_kmers": shared,
                    "containment": shared / int(kmers.size),
                }
            )

    out = osp.join(
        experiment_root,
        "database",
        "results",
        "host_two_representation_kmer_identity.json",
    )
    with open(out, "w") as out_handle:
        json.dump(
            {
                "k": K,
                "statistic": "containment = shared distinct canonical k-mers / the "
                "query's distinct canonical k-mers",
                "queries": query_meta,
                "targets": target_meta,
                "results": results,
                "marker_loci": MARKER_LOCI,
                "marker_gene_models": markers,
            },
            out_handle,
            indent=2,
        )
        out_handle.write("\n")
    for row in results:
        print(f"{row['query']:9s} in {row['target']:18s} {row['containment']:.4f}")
    for label, rows in markers.items():
        found = ", ".join(
            f"{r['gene']} {r['chromosome']} {r['length']} bp" for r in rows
        )
        print(f"{label:18s} marker gene models: {found or 'none'}")
    print(out)


if __name__ == "__main__":
    main()
