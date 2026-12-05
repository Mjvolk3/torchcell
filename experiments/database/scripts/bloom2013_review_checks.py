# experiments/database/scripts/bloom2013_review_checks.py
"""Review checks for Bloom 2013 (nature11867), recounted from the raw mirror.

Prints, as JSON: the replicate-slot counts of ``pheno_raw.Rdata`` and the segregant
with no value; the per-chromosome start offsets implied by the genome-wide marker
positions of ``BYxRM_GenoData.txt`` against the SGD R64-4-1 chromosome lengths, and
the share of markers whose released ref allele is the R64 base at the released
position; and the overlap with Bloom 2019 (``phenotypes.tsv.gz``): shared segregant
ids, cells equal between any pair of trait columns, and the correlations that bear on
the ``Magnesium_Sulfate`` / ``Manganese_Sulfate`` naming of trait 22.

Usage (from the repo root):
    python experiments/database/scripts/bloom2013_review_checks.py \
        $DATA_ROOT/torchcell-raw/bloomFindingSourcesMissing2013/data \
        $DATA_ROOT/data/sgd/genome/S288C_reference_genome_R64-4-1_20230830/S288C_reference_sequence_R64-4-1_20230830.fsa \
        $DATA_ROOT/torchcell-raw/bloomRareVariantsContribute2019/data/phenotypes.tsv.gz
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rdata

ROMAN = {
    "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8,
    "IX": 9, "X": 10, "XI": 11, "XII": 12, "XIII": 13, "XIV": 14, "XV": 15, "XVI": 16,
}  # fmt: skip


def read_fasta(path: Path) -> dict[int, str]:
    """Nuclear chromosomes 1..16 of the SGD reference FASTA."""
    seqs: dict[int, str] = {}
    current: int | None = None
    parts: list[str] = []
    for line in path.open():
        if line.startswith(">"):
            if current is not None:
                seqs[current] = "".join(parts)
            match = re.search(r"\[chromosome=(\w+)\]", line)
            current = ROMAN.get(match.group(1)) if match else None
            parts = []
        elif current is not None:
            parts.append(line.strip())
    if current is not None:
        seqs[current] = "".join(parts)
    return seqs


def replicate_counts(data: Path) -> dict[str, object]:
    released = rdata.read_rda(str(data / "pheno_raw.Rdata"))["pheno_raw"]
    slots = values = 0
    measured: set[str] = set()
    for by_segregant in released.values():
        for segregant, vector in by_segregant.items():
            arr = np.atleast_1d(np.asarray(vector, dtype=float))
            n = int((~np.isnan(arr)).sum())
            slots += arr.size
            values += n
            if n:
                measured.add(str(segregant))
    geno_header = (data / "BYxRM_GenoData.txt").open().readline().rstrip("\n")
    genotyped = geno_header.split("\t")[1:]
    return {
        "traits": len(released),
        "replicate_slots": slots,
        "replicate_values": values,
        "na_slots": slots - values,
        "genotyped_segregants": len(genotyped),
        "segregants_with_no_value": sorted(set(genotyped) - measured),
    }


def marker_coordinates(data: Path, fasta: Path) -> dict[str, object]:
    seqs = read_fasta(fasta)
    names = [
        line.split("\t", 1)[0]
        for i, line in enumerate((data / "BYxRM_GenoData.txt").open())
        if i > 0
    ]
    first_offset: dict[int, int] = {}
    ref_match = {-1: 0, 0: 0, 1: 0}
    for name in names:
        cumulative, chrom, pos, ref, _alt = name.split("_")
        number = int(chrom.removeprefix("chr"))
        first_offset.setdefault(number, int(cumulative) - int(pos))
        for shift in ref_match:
            start = int(pos) - 1 + shift
            ref_match[shift] += seqs[number][start : start + len(ref)].upper() == ref
    r64_offset = 0
    offsets = {}
    for number in range(1, 17):
        offsets[f"chr{number:02d}"] = {
            "release": first_offset[number],
            "r64": r64_offset,
            "difference": first_offset[number] - r64_offset,
        }
        r64_offset += len(seqs[number])
    return {
        "markers": len(names),
        "chromosome_start_offsets": offsets,
        "ref_is_r64_base_share_by_shift": {
            str(k): round(v / len(names), 4) for k, v in ref_match.items()
        },
    }


def bloom2019_overlap(data: Path, pheno2019: Path) -> dict[str, object]:
    p13 = pd.read_csv(data / "BYxRM_PhenoData.txt", sep="\t", index_col=0)
    p19 = pd.read_csv(pheno2019, sep="\t", index_col=0)
    shared = p19.index.intersection(p13.index)
    equal = compared = 0
    for a in p19.columns:
        x = p19.loc[shared, a].to_numpy(float)
        for b in p13.columns:
            y = p13.loc[shared, b].to_numpy(float)
            mask = ~np.isnan(x) & ~np.isnan(y)
            compared += int(mask.sum())
            equal += int(np.isclose(x[mask], y[mask], rtol=0, atol=1e-12).sum())

    def pearson(a: str, b: str) -> float:
        x, y = p19.loc[shared, a], p13.loc[shared, b]
        mask = x.notna() & y.notna()
        return round(float(np.corrcoef(x[mask], y[mask])[0, 1]), 3)

    pairs = [
        ("Manganese_Sulfate;;1", "Magnesium_Sulfate"),
        ("Manganese_Sulfate;;1", "Magnesium_Chloride"),
        ("Magnesium_Chloride;;1", "Magnesium_Sulfate"),
        ("Magnesium_Chloride;;1", "Magnesium_Chloride"),
    ]
    return {
        "shared_segregant_ids": len(shared),
        "cells_compared": compared,
        "cells_equal": equal,
        "pearson_2019_vs_2013": {f"{a} vs {b}": pearson(a, b) for a, b in pairs},
    }


def main(data: Path, fasta: Path, pheno2019: Path) -> dict[str, object]:
    return {
        "replicates": replicate_counts(data),
        "marker_coordinates": marker_coordinates(data, fasta),
        "bloom2019_overlap": bloom2019_overlap(data, pheno2019),
    }


if __name__ == "__main__":
    print(json.dumps(main(*(Path(a) for a in sys.argv[1:4])), indent=2))
