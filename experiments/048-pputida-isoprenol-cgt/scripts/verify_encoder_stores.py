# experiments/048-pputida-isoprenol-cgt/scripts/verify_encoder_stores.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.verify_encoder_stores]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/verify_encoder_stores
r"""Prove every encoder store opens from disk WITHOUT a rebuild.

A PyG ``InMemoryDataset`` builds its processed store the first time something
opens it, so two concurrent training jobs that are both the first to touch one
store race on writing it. The ladder runs up to four jobs at once over shared
stores, which makes "the store is already built" a precondition rather than a
convenience.

This checks it the only way that settles it: open each store in this process,
with the file's modification time read before and after, and refuse the store if
the file was written during the call. It also reads the per-gene tensor through
both access paths the stack uses, the integer index the model's width inference
takes (``ds[0]``) and the gene-id lookup the cell graph builds from, and counts
the genes carrying the typed-absence indicator.

Run from the worktree root with ``PYTHONPATH`` set to it::

    PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0 python \\
        experiments/048-pputida-isoprenol-cgt/scripts/verify_encoder_stores.py \\
        --encoders one_hot,random_768,codon_frequency,nt_v2,esm2,prot_t5,genslm
"""

from __future__ import annotations

import argparse
import json
import os.path as osp
import sys
import time
from typing import Any

from dotenv import load_dotenv

# The assembly is a sibling module, as it is for the trainer: the experiment's
# scripts import each other by name rather than through a package.
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

from pputida_cgt_data import (  # noqa: E402
    EMBEDDING_ALIASES,
    RESULTS,
    build_node_embeddings,
    pputida_genome,
)

load_dotenv()

VERIFICATION_PATH = osp.join(RESULTS, "encoder_store_verification.json")

#: Every KT2440 locus must be in every store, so the arms are like-for-like.
EXPECTED_GENES = 5729

#: Loci with no protein and no CDS, which the protein and codon encoders type as
#: absent and the nucleotide encoders have no gap for.
EXPECTED_TYPED_ABSENT = 165


def verify(requested: str, genome: Any) -> dict[str, Any]:
    """Open one store and measure that it loaded rather than built."""
    name = EMBEDDING_ALIASES.get(requested, requested)
    opened_at = time.time()
    dataset = build_node_embeddings(genome, (requested,))[requested]
    store_path = dataset.processed_paths[0]
    written_during_open = osp.getmtime(store_path) >= opened_at

    # A store keys its tensor by the model name the dataset class uses, which is
    # not always the name asked for (``one_hot`` opens ``one_hot_gene``).
    keys = list(dataset._data.embeddings)
    if len(keys) != 1:
        raise ValueError(f"{name}: expected one embedding key, found {keys}")
    key = keys[0]
    matrix = dataset._data.embeddings[key]
    by_index = dataset[0].embeddings[key]
    gene_ids = list(genome.gene_set)
    by_gene_id = dataset[gene_ids[0]].embeddings[key]
    absent_gene = "PP_16SA"  # no protein and no CDS
    absent_vector = dataset[absent_gene].embeddings[key]

    indicator = key.endswith("_typed_absence")
    n_absent = int((matrix[:, -1] == 1.0).sum()) if indicator else 0
    return {
        "requested_name": requested,
        "model_name": name,
        "store_embedding_key": key,
        "store_path": store_path,
        "loaded_from_disk_without_rebuild": not written_during_open,
        "per_gene_shape": list(by_gene_id.shape),
        "per_gene_shape_by_integer_index": list(by_index.shape),
        "collated_shape": list(matrix.shape),
        "n_genes": int(matrix.shape[0]),
        "covers_all_loci": int(matrix.shape[0]) == EXPECTED_GENES,
        "n_genes_missing_from_store": EXPECTED_GENES - int(matrix.shape[0]),
        "has_absence_indicator": indicator,
        "n_typed_absent": n_absent,
        "typed_absent_as_expected": (not indicator)
        or n_absent == EXPECTED_TYPED_ABSENT,
        "absent_example_gene": absent_gene,
        "absent_example_indicator": float(absent_vector[0, -1]),
        "absent_example_body_norm": float(absent_vector[0, :-1].norm()),
    }


def main() -> None:
    """Verify every encoder named on the command line and write the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoders", required=True, help="comma separated names")
    args = parser.parse_args()
    names = [n for n in args.encoders.split(",") if n]

    genome = pputida_genome()
    report: dict[str, Any] = {}
    for requested in names:
        report[requested] = verify(requested, genome)
        print(json.dumps(report[requested], indent=2), flush=True)

    with open(VERIFICATION_PATH, "w") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    print(f"wrote {VERIFICATION_PATH}")

    failures = [
        key
        for key, value in report.items()
        if not value["loaded_from_disk_without_rebuild"]
        or not value["covers_all_loci"]
        or not value["typed_absent_as_expected"]
    ]
    if failures:
        raise SystemExit(f"stores not ready for concurrent jobs: {', '.join(failures)}")
    print(
        "every store loads from disk, covers 5,729 loci, and types absence as expected"
    )


if __name__ == "__main__":
    main()
