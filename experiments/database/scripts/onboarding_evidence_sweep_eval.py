# experiments/database/scripts/onboarding_evidence_sweep_eval.py
# [[experiments.database.scripts.onboarding_evidence_sweep_eval]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/onboarding_evidence_sweep_eval.py
r"""Run the onboarding evidence sweep over the 2026-12-07 no-data re-check, read-only.

Reads the investigation's record list (slug, row, doi), sweeps each candidate
against the real library and raw mirrors with
:func:`torchcell.onboarding.evidence.sweep`, and writes every sweep, its rendered
prompt block and a summary into ``--out``. Nothing is written to the mirrors or to
the candidates' state directories. The summary checks the three leads the
investigation found by hand: Si 2017's ``si/si3.xlsx`` table, Handfield 2013's
archived lab URL and Liu 2021's YeastPhenome directory.

    PYTHONPATH=$PWD python experiments/database/scripts/onboarding_evidence_sweep_eval.py \
        --records $DATA_ROOT/torchcell-onboarding/investigation_2026-12-07/nodata.json \
        --out $DATA_ROOT/torchcell-onboarding/investigation_2026-12-07/sweep_eval
"""

import argparse
import json
import os
import time
from collections.abc import Callable
from pathlib import Path

from torchcell.onboarding.evidence import (
    EvidenceSweep,
    Fetcher,
    Lead,
    make_client,
    render,
    save_evidence,
    sweep,
)
from torchcell.onboarding.state import Candidate
from torchcell.onboarding.supplements import key_dir_for_doi

#: The lead the investigation found by hand, per slug, as a test on the leads.
EXPECTED: dict[str, tuple[str, Callable[[Lead], bool]]] = {
    "si2017": (
        "table si/si3.xlsx (6,272-row frequency sheet)",
        lambda x: x.kind == "table" and x.name == "si/si3.xlsx",
    ),
    "handfield2013": (
        "archived moseslab URL",
        lambda x: x.kind == "url" and "moseslab" in x.name and "archived" in x.detail,
    ),
    "liu2021": (
        "yp-data Datasets/34645498",
        lambda x: x.kind == "aggregator" and x.name.endswith("/34645498"),
    ),
}


def summarize(found: EvidenceSweep) -> dict[str, object]:
    """One row of the summary table."""
    kinds: dict[str, int] = {}
    for lead in found.leads:
        kinds[lead.kind] = kinds.get(lead.kind, 0) + 1
    row: dict[str, object] = {
        "slug": found.slug,
        "leads": len(found.leads),
        "by_kind": kinds,
        "files": len(found.files),
        "accessions": len(found.accessions),
        "urls": len(found.urls),
        "unchecked_urls": sum(1 for u in found.urls if u.check.outcome == "unchecked"),
        "row_matches": found.row_check.matches,
        "wall_s": found.wall_s,
        "network_s": found.network_s,
    }
    if found.slug in EXPECTED:
        label, test = EXPECTED[found.slug]
        hits: list[Lead] = [x for x in found.leads if test(x)]
        row["expected"] = label
        row["expected_found"] = [f"{x.id}: {x.name}" for x in hits]
    return row


def main() -> None:
    """Sweep every record and write the outputs and the summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data_root = Path(os.environ["DATA_ROOT"])
    library, raw = data_root / "torchcell-library", data_root / "torchcell-raw"
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for record in json.loads(args.records.read_text()):
        candidate = Candidate(
            slug=record["slug"], row_name=record["row"], doi=record["doi"]
        )
        key_dir = key_dir_for_doi(library, candidate.doi)
        if key_dir is None:
            raise ValueError(f"{candidate.slug}: {candidate.doi} is not mirrored")
        started = time.monotonic()
        with make_client() as http:
            found = sweep(candidate, key_dir, raw / key_dir.name, Fetcher(http))
        save_evidence(found, args.out / f"{candidate.slug}.json")
        (args.out / f"{candidate.slug}.prompt.md").write_text(render(found))
        row = summarize(found)
        row["total_s"] = round(time.monotonic() - started, 1)
        rows.append(row)
        print(json.dumps(row), flush=True)
    (args.out / "summary.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
