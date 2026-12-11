# experiments/044-organism-similarity/scripts/13_resequencing_cost.py
# [[experiments.044-organism-similarity.scripts.13_resequencing_cost]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/044-organism-similarity/scripts/13_resequencing_cost.py

"""What it would cost today to re-sequence the public genome record of each host species.

For every species of ``results/repository_census.csv`` the script prices two genome
counts under four price scenarios.

Counts:

- ``assembled``: the unique NCBI genomes (``ncbi_genomes``).
- ``potential``: assembled genomes plus deep read-only samples (``potential_genomes``).

Scenarios (each price is a quoted list price, read on the page on ``ACCESSED``):

- ``short_read_list``: SeqCenter Illumina whole-genome sequencing, 1 Gbp per sample.
- ``short_read_volume``: the same with SeqCenter's 5% discount above 48 samples.
- ``long_read_volume``: Plasmidsaurus Oxford Nanopore genome, bacterial price for
  bacteria and yeast price for every other species, with its 5% discount at 96 samples.
- ``reagent_floor``: one low-cost library (Baym et al. 2015) plus sequencing at a core
  facility's NovaSeq X flow-cell price per gigabase, at ``FLOOR_DEPTH`` times the species
  genome size. Consumables only: no labor, instrument, DNA extraction or analysis.

A discount is applied to every sample of a species, also for species with fewer samples
than the discount threshold, because the scenario is one campaign over all species.

Outputs, under ``results/``: ``resequencing_cost.json`` (quotes, scenarios, per-species
costs and totals) and ``resequencing_cost.csv``.

Run from the repo root:
``PYTHONPATH=. ~/miniconda3/envs/torchcell/bin/python
experiments/044-organism-similarity/scripts/13_resequencing_cost.py``.
"""

from __future__ import annotations

import os.path as osp
import sys

import pandas as pd
from pydantic import BaseModel, ConfigDict

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from orgsim_manifest import RESULTS_DIR  # noqa: E402

IN_CSV = osp.join(RESULTS_DIR, "repository_census.csv")
OUT_JSON = osp.join(RESULTS_DIR, "resequencing_cost.json")
OUT_CSV = osp.join(RESULTS_DIR, "resequencing_cost.csv")
ACCESSED = "2026-12-11"
FLOOR_DEPTH = 50
COUNTS = {"assembled": "ncbi_genomes", "potential": "potential_genomes"}


class PriceQuote(BaseModel):
    """One price, with the verbatim line it was read from."""

    model_config = ConfigDict(extra="forbid")

    key: str
    provider: str
    product: str
    usd: float
    unit: str
    quote: str
    source_url: str
    accessed: str


class SpeciesCost(BaseModel):
    """Cost of one species under every scenario, for both genome counts."""

    model_config = ConfigDict(extra="forbid")

    key: str
    display: str
    ncbi_group: str
    genome_size_median: int
    assembled: int
    potential: int
    usd_per_genome: dict[str, float]
    usd_assembled: dict[str, float]
    usd_potential: dict[str, float]


class CostReport(BaseModel):
    """``results/resequencing_cost.json``."""

    model_config = ConfigDict(extra="forbid")

    floor_depth: int
    quotes: list[PriceQuote]
    species: list[SpeciesCost]
    totals: dict[str, dict[str, dict[str, float]]]


QUOTES = [
    PriceQuote(
        key="seqcenter_1gbp",
        provider="SeqCenter",
        product="Illumina whole-genome sequencing, 1 Gbp",
        usd=100.0,
        unit="sample",
        quote="1 Gbp (6.67M Reads) | $100.00",
        source_url=(
            "https://www.seqcenter.com/service/illumina-dna-sequencing/"
            "illumina-whole-genome-sequencing/"
        ),
        accessed=ACCESSED,
    ),
    PriceQuote(
        key="seqcenter_discount",
        provider="SeqCenter",
        product="volume discount, fraction of list price",
        usd=0.95,
        unit="multiplier",
        quote="*Orders >48 Samples receive 5% discount",
        source_url=(
            "https://www.seqcenter.com/service/illumina-dna-sequencing/"
            "illumina-whole-genome-sequencing/"
        ),
        accessed=ACCESSED,
    ),
    PriceQuote(
        key="plasmidsaurus_bacteria",
        provider="Plasmidsaurus",
        product="bacterial genome, Oxford Nanopore, under 7 Mb",
        usd=90.0,
        unit="sample",
        quote="$90",
        source_url="https://www.plasmidsaurus.com/genome",
        accessed=ACCESSED,
    ),
    PriceQuote(
        key="plasmidsaurus_yeast",
        provider="Plasmidsaurus",
        product="yeast genome, Oxford Nanopore, under 20 Mb",
        usd=150.0,
        unit="sample",
        quote="$150",
        source_url="https://plasmidsaurus.com/yeast_sequencing",
        accessed=ACCESSED,
    ),
    PriceQuote(
        key="plasmidsaurus_discount",
        provider="Plasmidsaurus",
        product="volume discount, fraction of list price",
        usd=0.95,
        unit="multiplier",
        quote=(
            "Orders of 96 or more samples through your Dashboard automatically receive "
            "a 5% direct discount on the total price of that order."
        ),
        source_url="https://www.plasmidsaurus.com/faq",
        accessed=ACCESSED,
    ),
    PriceQuote(
        key="baym_library",
        provider="Baym et al. 2015, PLoS ONE 10:e0128036",
        product="library preparation",
        usd=8.0,
        unit="sample",
        quote="we achieve a cost of library preparation of $8 per sample",
        source_url="https://doi.org/10.1371/journal.pone.0128036",
        accessed=ACCESSED,
    ),
    PriceQuote(
        key="txgen_per_gb",
        provider="Texas A&M TxGen core, price list of June 11, 2026",
        product="NovaSeq X 25B 300 cycles flow cell",
        usd=3.20,
        unit="gigabase",
        quote=(
            "NovaSeq X 25B 300 cycles         Flowcell     $ 24,951     26,000     "
            "7,800       $ 3.20         $ 0.96"
        ),
        source_url="https://www.txgen.tamu.edu/wp-content/uploads/txgen/TxGen_Prices.pdf",
        accessed=ACCESSED,
    ),
]


def main() -> None:
    q = {quote.key: quote.usd for quote in QUOTES}
    census = pd.read_csv(IN_CSV)
    rows = []
    for row in census.itertuples():
        bacterial = row.ncbi_group == "bacteria"
        long_read = (
            q["plasmidsaurus_bacteria"] if bacterial else q["plasmidsaurus_yeast"]
        )
        gigabases = FLOOR_DEPTH * row.genome_size_median / 1e9
        per_genome = {
            "short_read_list": q["seqcenter_1gbp"],
            "short_read_volume": q["seqcenter_1gbp"] * q["seqcenter_discount"],
            "long_read_volume": long_read * q["plasmidsaurus_discount"],
            "reagent_floor": q["baym_library"] + q["txgen_per_gb"] * gigabases,
        }
        rows.append(
            SpeciesCost(
                key=row.key,
                display=row.display,
                ncbi_group=row.ncbi_group,
                genome_size_median=int(row.genome_size_median),
                assembled=int(row.ncbi_genomes),
                potential=int(row.potential_genomes),
                usd_per_genome={k: round(v, 2) for k, v in per_genome.items()},
                usd_assembled={
                    k: round(v * row.ncbi_genomes, 2) for k, v in per_genome.items()
                },
                usd_potential={
                    k: round(v * row.potential_genomes, 2)
                    for k, v in per_genome.items()
                },
            )
        )

    sets = {
        "all": lambda r: True,
        "without_ecoli": lambda r: r.key != "ecoli_mg1655",
        "eukaryotic": lambda r: r.ncbi_group != "bacteria",
        "scer": lambda r: r.key == "scer_s288c",
    }
    totals: dict[str, dict[str, dict[str, float]]] = {}
    for name, keep in sets.items():
        sub = [r for r in rows if keep(r)]
        totals[name] = {
            "genomes": {
                "assembled": float(sum(r.assembled for r in sub)),
                "potential": float(sum(r.potential for r in sub)),
            },
            "usd_assembled": {
                s: round(sum(r.usd_assembled[s] for r in sub), 2)
                for s in rows[0].usd_per_genome
            },
            "usd_potential": {
                s: round(sum(r.usd_potential[s] for r in sub), 2)
                for s in rows[0].usd_per_genome
            },
        }

    report = CostReport(
        floor_depth=FLOOR_DEPTH, quotes=QUOTES, species=rows, totals=totals
    )
    with open(OUT_JSON, "w") as fh:
        fh.write(report.model_dump_json(indent=2) + "\n")
    flat = []
    for r in rows:
        base = {
            "key": r.key,
            "display": r.display,
            "assembled": r.assembled,
            "potential": r.potential,
        }
        for s, v in r.usd_per_genome.items():
            base[f"usd_per_genome_{s}"] = v
            base[f"usd_assembled_{s}"] = r.usd_assembled[s]
            base[f"usd_potential_{s}"] = r.usd_potential[s]
        flat.append(base)
    pd.DataFrame(flat).to_csv(OUT_CSV, index=False)
    for name, block in totals.items():
        print(name, block["genomes"], block["usd_assembled"], block["usd_potential"])
    print(f"wrote {OUT_JSON}")
    print(f"wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
