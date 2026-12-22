# experiments/048-pputida-isoprenol-cgt/scripts/build_encoder_stores.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.build_encoder_stores]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/build_encoder_stores
r"""Build the per-gene embedding stores of the KT2440 encoder ladder.

Every encoder goes through :func:`pputida_cgt_data.build_node_embeddings`, which
is the one entry point the trainer uses, so building a store here also exercises
the name the trainer will pass. The measured result of each build is appended to
``results/encoder_provenance.json``: the checkpoint, the embedding dimension, the
gene count, how many genes are typed absent, the sequence rule, the store path,
the wall clock and the device.

Run one encoder at a time, pinned to a free card, from the worktree root with
``PYTHONPATH`` set to it (as ``gh_train_048.slurm`` does), so ``torchcell``
resolves to this checkout rather than the installed one::

    PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0 python \\
        experiments/048-pputida-isoprenol-cgt/scripts/build_encoder_stores.py \\
        --encoders nt_v2

The store is ``$DATA_ROOT/data/pputida/kt2440/<family>_embedding/processed/
<name>.pt``, which PyG reuses if it is already there, so a second run of the same
name measures the load rather than the build and says so in ``rebuilt``.
"""

from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import sys
import time
from typing import Any

import torch
from dotenv import load_dotenv

# The assembly is a sibling module, as it is for the trainer: the experiment's
# scripts import each other by name rather than through a package.
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

from pputida_cgt_data import (  # noqa: E402
    EMBEDDING_ALIASES,
    RESULTS,
    VALID_EMBEDDING_NAMES,
    build_node_embeddings,
    pputida_genome,
)

load_dotenv()

PROVENANCE_PATH = osp.join(RESULTS, "encoder_provenance.json")

#: What sequence each name reads, and which checkpoint reads it. The rule is the
#: claim a reader of the ladder needs, so it is written beside the numbers rather
#: than left in the code.
SEQUENCE_RULE: dict[str, dict[str, str]] = {
    "one_hot": {
        "checkpoint": "none (one-hot of the gene id)",
        "sequence": "no sequence; an identity feature over the 5,729 loci",
    },
    "cds_codon_frequency_typed_absence": {
        "checkpoint": "none (counted codons)",
        "sequence": "the spliced CDS, all of it; typed absence on 165",
    },
    "nt_v2_50m_gene_body_12288": {
        "checkpoint": "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species",
        "sequence": (
            "gene body: the locus span itself (gene.seq), truncated to 12,288 bases "
            "from the 5' end. Not an upstream window: the median intergenic gap is "
            "88 bp and only 0.7% of genes have 1,000 bp of clear upstream."
        ),
    },
    "nt_v2_500m_gene_body_12288": {
        "checkpoint": "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species",
        "sequence": (
            "gene body: the locus span itself (gene.seq), truncated to 12,288 bases "
            "from the 5' end. Not an upstream window: the median intergenic gap is "
            "88 bp and only 0.7% of genes have 1,000 bp of clear upstream."
        ),
    },
    "esm2_t6_8M_UR50D_typed_absence": {
        "checkpoint": "facebook/esm2_t6_8M_UR50D",
        "sequence": "the protein, truncated to 1,022 residues; typed absence on 165",
    },
    "esm2_t12_35M_UR50D_typed_absence": {
        "checkpoint": "facebook/esm2_t12_35M_UR50D",
        "sequence": "the protein, truncated to 1,022 residues; typed absence on 165",
    },
    "esm2_t30_150M_UR50D_typed_absence": {
        "checkpoint": "facebook/esm2_t30_150M_UR50D",
        "sequence": "the protein, truncated to 1,022 residues; typed absence on 165",
    },
    "esm2_t33_650M_UR50D_typed_absence": {
        "checkpoint": "facebook/esm2_t33_650M_UR50D",
        "sequence": "the protein, truncated to 1,022 residues; typed absence on 165",
    },
    "prot_t5_xl_uniref50_typed_absence": {
        "checkpoint": "Rostlab/prot_t5_xl_uniref50",
        "sequence": (
            "the whole protein, no truncation (the longest KT2440 protein is 8,682 "
            "residues against a declared 40,000); typed absence on 165"
        ),
    },
    "genslm_25M_patric_typed_absence": {
        "checkpoint": "genslm_25M_patric (PATRIC weights, $DATA_ROOT/models/genslm)",
        "sequence": (
            "the spliced CDS, truncated to 6,144 nucleotides (2,048 codons, in "
            "frame); typed absence on 165"
        ),
    },
    "genslm_250M_patric_typed_absence": {
        "checkpoint": "genslm_250M_patric (PATRIC weights, $DATA_ROOT/models/genslm)",
        "sequence": (
            "the spliced CDS, truncated to 6,144 nucleotides (2,048 codons, in "
            "frame); typed absence on 165"
        ),
    },
}


def rule_for(name: str) -> dict[str, str]:
    """The checkpoint and sequence rule of a model name, random sizes included."""
    if name.startswith("random_"):
        return {
            "checkpoint": "none (a fixed random vector per gene)",
            "sequence": (
                f"no sequence; the {name.split('_')[1]}-dimensional random floor "
                "over the 5,729 loci"
            ),
        }
    return SEQUENCE_RULE[name]


def device_name() -> str:
    """The device the build ran on, named as the machine names it."""
    if not torch.cuda.is_available():
        return "cpu"
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "all")
    return f"cuda:{torch.cuda.get_device_name(0)} (CUDA_VISIBLE_DEVICES={visible})"


def measure(name: str, dataset: Any) -> dict[str, Any]:
    """Read the built store back and measure what the ladder needs to know.

    The collated store holds one ``[n_genes, dim]`` tensor per model name, which
    is what the gene-id lookup slices, so the counts are read off that tensor
    rather than by walking the dataset.
    """
    # A store keys its tensor by the model name the dataset class uses, which is
    # not always the name asked for (``one_hot`` opens ``one_hot_gene``), so the
    # key is read off the store rather than assumed.
    keys = list(dataset._data.embeddings)
    if len(keys) != 1:
        raise ValueError(f"{name}: expected one embedding key, found {keys}")
    matrix = dataset._data.embeddings[keys[0]]
    indicator_last = keys[0].endswith("_typed_absence")
    absent = int((matrix[:, -1] == 1.0).sum()) if indicator_last else 0
    all_zero = int((matrix.abs().sum(dim=1) == 0).sum())
    if indicator_last:
        # An absent gene is zero everywhere but the indicator, so no row of the
        # store is all zero once the indicator is counted.
        zero_body = int((matrix[:, :-1].abs().sum(dim=1) == 0).sum())
    else:
        zero_body = all_zero
    return {
        "store_embedding_key": keys[0],
        "embedding_dim": int(matrix.shape[1]),
        "n_genes": int(matrix.shape[0]),
        "n_genes_in_dataset": len(dataset),
        "n_typed_absent": absent,
        "has_absence_indicator": indicator_last,
        "n_rows_with_zero_embedding_body": zero_body,
    }


def build(requested: str, genome: Any) -> dict[str, Any]:
    """Build (or open) one encoder's store and return its provenance record."""
    name = EMBEDDING_ALIASES.get(requested, requested)
    start = time.time()
    dataset = build_node_embeddings(genome, (requested,))[requested]
    elapsed = time.time() - start
    store_path = dataset.processed_paths[0]
    # The store is rebuilt when its file was written during this call; otherwise
    # PyG reused one already on disk and the wall clock is a load, not a build.
    store_existed = osp.getmtime(store_path) < start
    record: dict[str, Any] = {
        "requested_name": requested,
        "model_name": name,
        "checkpoint": rule_for(name)["checkpoint"],
        "sequence_rule": rule_for(name)["sequence"],
        "store_path": store_path,
        "store_bytes": osp.getsize(store_path),
        "build_wall_clock_seconds": round(elapsed, 1),
        "rebuilt": not store_existed,
        "device": device_name(),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    record.update(measure(name, dataset))
    return record


def main() -> None:
    """Build every encoder named on the command line, then write the provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--encoders",
        required=True,
        help=f"comma separated; valid: {', '.join(VALID_EMBEDDING_NAMES)}",
    )
    args = parser.parse_args()
    names = [n for n in args.encoders.split(",") if n]

    genome = pputida_genome()
    records: dict[str, Any] = {}
    if osp.exists(PROVENANCE_PATH):
        with open(PROVENANCE_PATH) as handle:
            records = json.load(handle)

    for name in names:
        print(f"=== {name} ===", flush=True)
        record = build(name, genome)
        records[name] = record
        print(json.dumps(record, indent=2), flush=True)
        os.makedirs(RESULTS, exist_ok=True)
        with open(PROVENANCE_PATH, "w") as handle:
            json.dump(records, handle, indent=2, sort_keys=True)
    print(f"wrote {PROVENANCE_PATH}")


if __name__ == "__main__":
    main()
