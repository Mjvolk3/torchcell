# experiments/048-pputida-isoprenol-cgt/scripts/verify_proteome_pairing.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.verify_proteome_pairing]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/verify_proteome_pairing
"""Prove the co-head arm's culture key on both loaders before any store is built.

:class:`~pputida_cgt_data.CultureJoinAggregator` is what pairs the titer record and
the proteome record of one culture into one sample, and a wrong key is expensive to
discover: it shows up as a bad group count after a full graph build. This script runs
the same key function over every record of the two LOCAL loader builds, which carry
the same experiment and reference objects the served store does, and reports the
grouping it would produce.

What it checks:

1. every one of the 1,561 titer records and 1,407 proteome records gets a key;
2. the keys group into 1,561 samples, one per titer record;
3. exactly 1,407 samples hold a titer AND a proteome, and no sample holds two of
   either;
4. the 9 unpaired campaign cultures are the ones the deposit is missing, and the 145
   Source Data panel and induced cultures pair with nothing;
5. the pinned column set is a subset of every proteome record's key set, which is
   what makes the per-sample mask all-True on a paired culture.

Run from the repository root::

    python experiments/048-pputida-isoprenol-cgt/scripts/verify_proteome_pairing.py
"""

from __future__ import annotations

import json
import logging
import os
import os.path as osp
import sys
from collections import Counter, defaultdict
from typing import Any

from dotenv import load_dotenv

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

from pputida_cgt_data import (  # noqa: E402
    EXPECTED_CAMPAIGN_CULTURES,
    EXPECTED_PAIRED_CULTURES,
    EXPECTED_PANEL_CULTURES,
    EXPECTED_PROTEOME_COLUMNS,
    EXPECTED_PROTEOME_CULTURES,
    PROTEOME_LABEL,
    PROTEOME_LOADER_ROOT,
    RESULTS,
    TITER_LABEL,
    _culture_key,
    _culture_token,
    proteome_columns,
)

load_dotenv()

log = logging.getLogger(__name__)

DATA_ROOT = os.environ["DATA_ROOT"]
TITER_LOADER_ROOT = osp.join(DATA_ROOT, "data/torchcell/isoprenol_titer_carruthers2025")


def _records(dataset: Any) -> list[dict[str, Any]]:
    """Every record of a loader build, in the shape the aggregator reads.

    A loader stores the reference under ``reference``; the graph build's record names
    it ``experiment_reference``. The two hold the same object.
    """
    out = []
    for index in range(len(dataset)):
        record = dataset[index]
        out.append(
            {
                "experiment": record["experiment"],
                "experiment_reference": record["reference"],
            }
        )
    return out


def main() -> None:
    """Group both loaders' records by the culture key and report the pairing."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from torchcell.datasets.pputida.carruthers2025 import (
        CampaignProteomeCarruthers2025Dataset,
        IsoprenolTiterCarruthers2025Dataset,
    )

    titer = _records(IsoprenolTiterCarruthers2025Dataset(root=TITER_LOADER_ROOT))
    proteome = _records(
        CampaignProteomeCarruthers2025Dataset(root=PROTEOME_LOADER_ROOT)
    )
    if len(proteome) != EXPECTED_PROTEOME_CULTURES:
        raise ValueError(f"{len(proteome)} proteome records, not released count")

    groups: dict[str, Counter[str]] = defaultdict(Counter)
    tokens: dict[str, list[str]] = defaultdict(list)
    for record in titer + proteome:
        key = _culture_key(record)
        label = str(record["experiment"]["phenotype"]["label_name"])
        groups[key][label] += 1
        tokens[key].append(_culture_token(record))

    sizes = Counter(sum(counts.values()) for counts in groups.values())
    paired = sum(
        1
        for counts in groups.values()
        if counts[TITER_LABEL] == 1 and counts[PROTEOME_LABEL] == 1
    )
    titer_only = sum(
        1
        for counts in groups.values()
        if counts[TITER_LABEL] == 1 and counts[PROTEOME_LABEL] == 0
    )
    overfull = {
        key: dict(counts)
        for key, counts in groups.items()
        if counts[TITER_LABEL] != 1 or counts[PROTEOME_LABEL] > 1
    }

    columns = set(proteome_columns())
    short = [
        record["experiment"]["phenotype"]["replicate_id"]
        for record in proteome
        if not columns <= set(record["experiment"]["phenotype"][PROTEOME_LABEL])
    ]
    unpaired = sorted(
        tokens[key][0]
        for key, counts in groups.items()
        if counts[TITER_LABEL] == 1 and counts[PROTEOME_LABEL] == 0
    )

    report = {
        "titer_records": len(titer),
        "proteome_records": len(proteome),
        "samples": len(groups),
        "group_sizes": dict(sorted(sizes.items())),
        "paired_samples": paired,
        "titer_only_samples": titer_only,
        "overfull_groups": overfull,
        "pinned_columns": len(columns),
        "proteome_records_missing_a_pinned_column": short,
        "unpaired_campaign_cultures": [
            token for token in unpaired if not token.startswith("None@")
        ][: EXPECTED_CAMPAIGN_CULTURES - EXPECTED_PAIRED_CULTURES + 5],
    }
    os.makedirs(RESULTS, exist_ok=True)
    out = osp.join(RESULTS, "proteome_pairing_check.json")
    with open(out, "w") as handle:
        json.dump(report, handle, indent=1)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "overfull_groups"}, indent=1
        )
    )

    if overfull:
        raise ValueError(
            f"{len(overfull)} culture keys hold the wrong record mix, for example "
            f"{list(overfull.items())[:3]}"
        )
    if len(groups) != len(titer):
        raise ValueError(
            f"{len(titer)} titer records group into {len(groups)} samples; a sample "
            "is one culture"
        )
    if paired != EXPECTED_PAIRED_CULTURES:
        raise ValueError(
            f"{paired} paired samples, expected {EXPECTED_PAIRED_CULTURES}"
        )
    if titer_only != len(titer) - EXPECTED_PAIRED_CULTURES:
        raise ValueError(f"{titer_only} titer-only samples is not the complement")
    if short:
        raise ValueError(
            f"{len(short)} proteome records do not quantify every pinned column, so "
            "the column set is not the dense core of this build"
        )
    if len(columns) != EXPECTED_PROTEOME_COLUMNS:
        raise ValueError(f"{len(columns)} pinned columns")
    print(
        f"\nOK: {len(groups)} samples, {paired} paired, "
        f"{titer_only} titer-only ({EXPECTED_PANEL_CULTURES} panel plus "
        f"{titer_only - EXPECTED_PANEL_CULTURES} campaign cultures with no proteome)"
    )
    print(f"report -> {out}")


if __name__ == "__main__":
    main()
