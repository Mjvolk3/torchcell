# experiments/048-pputida-isoprenol-cgt/scripts/campaign_cycle_audit.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.campaign_cycle_audit]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/campaign_cycle_audit
"""The campaign's per-cycle shape, measured from the BUILT KG 5.0 dataset.

Every number the split design rests on is derived here from the cell-graph
dataset that the model trains on, not from the shared analysis CSV and not from
the paper: cultures and designs per cycle, how many targets a design carries, how
many genes each cycle draws from, how many of a cycle's designs are new, and how
unevenly the genes are used. Running it is also an end-to-end check of the cycle
join, because :func:`pputida_cgt_data.campaign_table` refuses to return a table
whose per-cycle counts are not the released ones.

The one number here that the split design turns on: rounds 1 to 6 introduce NO
gene that cycle 0 did not already screen alone. ``genes_first_seen_after_cycle_0``
is therefore expected to be empty, and a gene-generalization split cannot be
paired with a forward round.

Writes ``results/campaign_cycle_audit.json`` and
``results/campaign_per_cycle.csv``.

    python experiments/048-pputida-isoprenol-cgt/scripts/campaign_cycle_audit.py
"""

from __future__ import annotations

import json
import os
import os.path as osp
import sys
from collections import Counter

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

from pputida_cgt_data import LOCUS_TAG_RE, build_dataset, campaign_table  # noqa: E402

load_dotenv()

RESULTS = osp.join(
    os.environ["EXPERIMENT_ROOT"], "048-pputida-isoprenol-cgt", "results"
)


def targets_of(construct: str) -> list[str]:
    """The CRISPRi target locus tags of a released construct name."""
    return LOCUS_TAG_RE.findall(construct)


def per_cycle(table: pd.DataFrame) -> pd.DataFrame:
    """One row per DBTL cycle: cultures, designs, targets, genes, new designs."""
    campaign = table[table.is_campaign].copy()
    campaign["targets"] = campaign["construct"].map(targets_of)
    rows = []
    seen_designs: set[str] = set()
    for cycle in sorted(campaign.cycle.unique()):
        inside = campaign[campaign.cycle == cycle]
        designs = set(inside.construct)
        genes = {gene for targets in inside["targets"] for gene in targets}
        rows.append(
            {
                "cycle": int(cycle),
                "cultures": int(len(inside)),
                "designs": int(len(designs)),
                "new_designs": int(len(designs - seen_designs)),
                "genes": int(len(genes)),
                "min_targets": int(inside.n_targets.min()),
                "max_targets": int(inside.n_targets.max()),
                "mean_titer": float(inside.titer.mean()),
                "control_titer": float(inside.control_titer.iloc[0]),
                "cultures_passing_filter": int(inside.passed_crispri_filter.sum()),
            }
        )
        seen_designs |= designs
    return pd.DataFrame(rows)


def gene_usage(table: pd.DataFrame) -> dict[str, object]:
    """How unevenly the campaign uses its genes, and when each first appears."""
    campaign = table[table.is_campaign].copy()
    campaign["targets"] = campaign["construct"].map(targets_of)
    designs = campaign.drop_duplicates("construct")
    usage: Counter[str] = Counter()
    for targets in designs["targets"]:
        for gene in set(targets):
            usage[gene] += 1
    first_cycle: dict[str, int] = {}
    for cycle in sorted(campaign.cycle.unique()):
        for targets in campaign.loc[campaign.cycle == cycle, "targets"]:
            for gene in targets:
                first_cycle.setdefault(gene, int(cycle))
    combination = campaign[campaign.cycle > 0].drop_duplicates("construct")
    combination_usage: Counter[str] = Counter()
    for targets in combination["targets"]:
        for gene in set(targets):
            combination_usage[gene] += 1
    return {
        "genes": len(usage),
        "genes_first_seen_after_cycle_0": {
            gene: cycle for gene, cycle in sorted(first_cycle.items()) if cycle > 0
        },
        "most_used_gene": max(usage.items(), key=lambda kv: kv[1]),
        "genes_in_exactly_one_design": sum(1 for n in usage.values() if n == 1),
        "combination_genes": len(combination_usage),
        "combination_designs": int(len(combination)),
        "genes_with_ten_or_more_combination_designs": sorted(
            gene for gene, n in combination_usage.items() if n >= 10
        ),
        "top_combination_genes": dict(combination_usage.most_common(10)),
    }


def main() -> None:
    """Build the dataset, join the cycle and write the audit."""
    os.makedirs(RESULTS, exist_ok=True)
    dataset = build_dataset(embedding_names=(), use_metabolism=False)
    table = campaign_table(dataset)
    cycles = per_cycle(table)
    usage = gene_usage(table)
    campaign = table[table.is_campaign]
    audit = {
        "served_records": int(len(dataset)),
        "campaign_cultures": int(len(campaign)),
        "panel_and_induced_cultures": int((~table.is_campaign).sum()),
        "strain_cycles": int(len(campaign.drop_duplicates(["construct", "cycle"]))),
        "distinct_constructs": int(campaign.construct.nunique()),
        "cultures_passing_filter": int(campaign.passed_crispri_filter.sum()),
        "per_cycle": cycles.to_dict("records"),
        "gene_usage": usage,
    }
    cycles.to_csv(osp.join(RESULTS, "campaign_per_cycle.csv"), index=False)
    with open(
        osp.join(RESULTS, "campaign_cycle_audit.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(audit, handle, indent=2)
        handle.write("\n")
    print(cycles.to_string(index=False))
    print(json.dumps(usage, indent=2))
    print(f"records {audit['served_records']}, campaign {audit['campaign_cultures']}")
    print(f"results -> {RESULTS}")


if __name__ == "__main__":
    main()
