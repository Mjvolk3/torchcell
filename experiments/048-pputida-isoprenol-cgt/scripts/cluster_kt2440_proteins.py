# experiments/048-pputida-isoprenol-cgt/scripts/cluster_kt2440_proteins.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.cluster_kt2440_proteins]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/cluster_kt2440_proteins
"""Cluster the KT2440 proteins by sequence identity with MMseqs2.

The sequence-similarity split of the cycle-0 screen keeps a cluster whole, so
two genes in different clusters have no reported hit at or above the threshold.
The parameters are EXACTLY those of
``experiments/050-ecoli-benchmark/scripts/cluster_proteins.py``, so a similarity
split of this task and one of the E. coli tasks mean the same thing: every
protein-coding gene is searched against every other with ``mmseqs easy-search``
at coverage 0.8 of both sequences, sensitivity 7.5, E-value 1e-3, one thread, and
a cluster is a connected component of the hit graph (single linkage).

The WHOLE proteome is clustered, not just the campaign's 121 CRISPRi targets, for
the same reason 050 clusters a whole genome: single linkage through a third
protein is real relatedness, and a target pair linked only through a non-target
is still a pair this split must not separate. Clustering the targets alone would
report them as unrelated.

Writes ``results/clusters/<assembly_set>.seqid<NN>.tsv`` (``locus_tag``,
``cluster``; a cluster is named by its first locus tag in sorted order) and
``clusters.json`` with the MMseqs2 version, the binary's sha256 and the counts.

    python experiments/048-pputida-isoprenol-cgt/scripts/cluster_kt2440_proteins.py \
        --mmseqs /scratch/projects/torchcell-scratch/tools/mmseqs2/mmseqs/bin/mmseqs
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import os.path as osp
import subprocess
import tempfile

import pandas as pd
from dotenv import load_dotenv
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from torchcell.datasets.bacteria_common import bacterial_genome

ASSEMBLY_SET = "pputida_KT2440_ASM756v2"
THRESHOLDS = (30, 50)


def main() -> None:
    """Cluster the KT2440 proteome at both thresholds and write the tables."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--mmseqs", required=True, help="path of the mmseqs binary")
    args = parser.parse_args()
    load_dotenv(".env")
    out = osp.join(
        os.environ["EXPERIMENT_ROOT"],
        "048-pputida-isoprenol-cgt",
        "results",
        "clusters",
    )
    os.makedirs(out, exist_ok=True)
    version = subprocess.check_output([args.mmseqs, "version"], text=True).strip()
    with open(args.mmseqs, "rb") as handle:
        binary_sha256 = hashlib.sha256(handle.read()).hexdigest()
    summary: dict[str, object] = {
        "mmseqs_version": version,
        "mmseqs_binary_sha256": binary_sha256,
        "command": "mmseqs easy-search <fasta> <fasta> <hits> <tmp> --min-seq-id <t> "
        "-c 0.8 --cov-mode 0 -s 7.5 -e 1e-3 --max-seqs 5000 --threads 1, then connected "
        "components of the hit graph",
        "parameters_from": "experiments/050-ecoli-benchmark/scripts/cluster_proteins.py",
        "assembly_set": ASSEMBLY_SET,
        "clusters": {},
    }
    genome = bacterial_genome("pputida", "KT2440")
    proteins = {}
    for locus in sorted(genome.gene_set):
        protein = genome[locus].protein
        if protein is not None and len(protein.seq) > 0:
            proteins[locus] = str(protein.seq).rstrip("*")
    counts: dict[str, dict[str, int]] = {}
    for threshold in THRESHOLDS:
        with tempfile.TemporaryDirectory() as work:
            fasta = osp.join(work, "proteins.faa")
            with open(fasta, "w", encoding="utf-8") as handle:
                for locus, sequence in proteins.items():
                    handle.write(f">{locus}\n{sequence}\n")
            hits = osp.join(work, "hits.m8")
            subprocess.run(
                [
                    args.mmseqs,
                    "easy-search",
                    fasta,
                    fasta,
                    hits,
                    osp.join(work, "tmp"),
                    "--min-seq-id",
                    str(threshold / 100),
                    "-c",
                    "0.8",
                    "--cov-mode",
                    "0",
                    "-s",
                    "7.5",
                    "-e",
                    "1e-3",
                    "--max-seqs",
                    "5000",
                    "--threads",
                    "1",
                    "-v",
                    "1",
                ],
                check=True,
            )
            pairs = pd.read_csv(hits, sep="\t", header=None, usecols=[0, 1], dtype=str)
        order = sorted(proteins)
        index = {locus: i for i, locus in enumerate(order)}
        graph = coo_matrix(
            (
                [1] * len(pairs),
                ([index[q] for q in pairs[0]], [index[t] for t in pairs[1]]),
            ),
            shape=(len(order), len(order)),
        )
        _, component = connected_components(graph, directed=False)
        first: dict[int, str] = {}
        for locus, c in zip(order, component):
            first.setdefault(int(c), locus)
        table = pd.DataFrame(
            {"locus_tag": order, "cluster": [first[int(c)] for c in component]}
        )
        table = table[["locus_tag", "cluster"]].sort_values("locus_tag")
        if set(table["locus_tag"]) != set(proteins):
            raise SystemExit("the clustering does not cover every protein")
        name = f"{ASSEMBLY_SET}.seqid{threshold}"
        table.to_csv(osp.join(out, f"{name}.tsv"), sep="\t", index=False)
        sizes = table["cluster"].value_counts()
        counts[name] = {
            "proteins": len(table),
            "clusters": int(len(sizes)),
            "proteins_in_clusters_of_two_or_more": int(sizes[sizes > 1].sum()),
            "largest_cluster": int(sizes.max()),
        }
        print(name, counts[name])
    summary["clusters"] = counts
    with open(osp.join(out, "clusters.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
