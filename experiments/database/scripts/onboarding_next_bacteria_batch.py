# experiments/database/scripts/onboarding_next_bacteria_batch.py
# [[experiments.database.scripts.onboarding_next_bacteria_batch]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/onboarding_next_bacteria_batch.py
"""Write the next bacterial onboarding batch: the E. coli and P. putida rows ready to run.

The bacterial sibling of ``onboarding_next_batch.py``, with the same readiness rule.
A row of ``build_bacteria_candidate_datasets_table.py`` is ready when the table marks
it ``candidate``, its primary paper is filed in the Zotero ``database`` collection
tree with a PDF, no E. coli or P. putida loader names its DOI, and no earlier batch
file of any organism (``onboarding_*_batch_*.json`` beside this script) and no state
record under ``$DATA_ROOT/torchcell-onboarding/`` holds it. Rows keep the table's
ranking. A slug is the first author and year when the row's name starts that way
(``Werner 2023 beta-ketoadipate`` is ``werner2023``), else ``slugify`` of the name.
Every slug is unique across all those batch files and state records: a slug
already taken by another paper gets the next letter (``sousa2013b`` is the yeast
precedent).

Every row no loader serves is printed: the ready ones, then the rest with the reason
each is not batched (table status ``blocked`` or ``aggregation``, paper not filed with
where Zotero holds it, already started), so the owner sees the whole list. The state
records are only read.

    python experiments/database/scripts/onboarding_next_bacteria_batch.py --name 01
"""

import argparse
import json
import os
import re
import string
from pathlib import Path

from build_bacteria_candidate_datasets_table import ranked
from build_candidate_papers_needed_table import held_where, holdings, norm, served_dois
from dotenv import load_dotenv
from pydantic import BaseModel

from torchcell.onboarding.state import STATE_FILENAME, slugify

HERE = Path(__file__).parent
REPO = HERE.parents[2]
BACTERIA_LOADERS = ("torchcell/datasets/ecoli", "torchcell/datasets/pputida")
ORGANISM = {"E. coli": "ecoli", "P. putida": "pputida"}
BATCH_GLOB = "onboarding_*_batch_*.json"


class Row(BaseModel):
    """One bacterial row no loader serves, and what the draw decided for it."""

    rank: int
    row_name: str
    doi: str
    slug: str
    organism: str
    status: str
    held: str
    reason: str = ""


def started(rewritten: Path) -> tuple[dict[str, str], dict[str, str]]:
    """DOIs and slugs already taken, each with where: batch files and state records.

    ``rewritten`` is the batch file this draw writes, which is not an earlier batch:
    drawing the same batch again gives the same rows.
    """
    dois: dict[str, str] = {}
    slugs: dict[str, str] = {}
    for path in sorted(set(HERE.glob(BATCH_GLOB)) - {rewritten}):
        for r in json.loads(path.read_text()):
            dois.setdefault(norm(r["doi"]), path.name)
            slugs.setdefault(r.get("slug") or slugify(r["row_name"]), path.name)
    root = Path(os.environ["DATA_ROOT"]) / "torchcell-onboarding"
    for path in sorted(root.glob(f"*/{STATE_FILENAME}")):
        candidate = json.loads(path.read_text())["candidate"]
        where = f"state record {path.parent.name}"
        dois.setdefault(norm(candidate["doi"]), where)
        slugs.setdefault(candidate["slug"], where)
    for path in sorted(root.iterdir()):
        if path.is_dir():
            slugs.setdefault(path.name, "state directory")
    return dois, slugs


AUTHOR_YEAR = re.compile(r"^([A-Za-z]+)\s+((?:19|20)\d{2})\b")


def row_slug(name: str) -> str:
    """``<author><year>`` when the name starts so, else :func:`slugify` of it."""
    found = AUTHOR_YEAR.match(name)
    return f"{found.group(1).lower()}{found.group(2)}" if found else slugify(name)


def unique_slug(base: str, taken: set[str]) -> str:
    """``base``, else ``base`` with the first letter from ``b`` that frees it."""
    if base not in taken:
        return base
    return next(base + c for c in string.ascii_lowercase[1:] if base + c not in taken)


def batch_path(name: str) -> Path:
    """The batch file a draw named ``name`` writes."""
    return HERE / f"onboarding_bacteria_batch_{name}.json"


def draw(rewritten: Path) -> list[Row]:
    """Every row no bacterial loader names, ready ones with an empty ``reason``."""
    served = served_dois(BACTERIA_LOADERS)
    held_in = holdings()
    dois, slugs = started(rewritten)
    taken = set(slugs)
    out: list[Row] = []
    for rank, c in enumerate(ranked()[0], start=1):
        doi = norm(c.url.split("doi.org/", 1)[1])
        if doi in served:
            continue
        filed = doi in held_in.db_pdf
        row = Row(
            rank=rank,
            row_name=c.name,
            doi=doi,
            slug="",
            organism=ORGANISM[c.organism],
            status=c.status,
            held="database, with PDF" if filed else held_where(doi, held_in)[0],
        )
        if c.status == "blocked":
            reason = "table status blocked" + (
                f": {c.schema_need}" if c.schema_need else ""
            )
        elif c.status == "aggregation":
            reason = "table status aggregation: not net new until split by source study"
        elif doi in dois:
            reason = f"already started ({dois[doi]})"
        elif not filed:
            reason = f"paper not filed in Zotero database with a PDF ({row.held})"
        else:
            reason = ""
            row.slug = unique_slug(row_slug(c.name), taken)
            taken.add(row.slug)
        out.append(row.model_copy(update={"reason": reason}))
    return out


def main() -> None:
    """Write the batch file and print every unserved row with its decision."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="batch label, for example 01")
    parser.add_argument("--size", type=int, default=25)
    args = parser.parse_args()
    load_dotenv(REPO / ".env")
    out = batch_path(args.name)
    rows = draw(out)
    ready = [r for r in rows if not r.reason]
    batch = ready[: args.size]
    out.write_text(
        json.dumps(
            [
                r.model_dump(include={"row_name", "doi", "slug", "organism"})
                for r in batch
            ],
            indent=1,
        )
        + "\n"
    )
    print(f"ready ({len(batch)} of {len(ready)} batched):")
    for r in batch:
        print(f"{r.rank:>4}  {r.organism:<8} {r.slug:<16} {r.row_name}")
    print("\nnot batched:")
    for r in rows:
        if r.reason:
            print(f"{r.rank:>4}  {r.organism:<8} {r.row_name:<48} {r.reason}")
    counts = {
        "unserved": len(rows),
        "ready": len(ready),
        "blocked": sum(r.status == "blocked" for r in rows),
        "aggregation": sum(r.status == "aggregation" for r in rows),
        "not filed": sum(r.reason.startswith("paper not filed") for r in rows),
        "already started": sum(r.reason.startswith("already started") for r in rows),
    }
    print("\n" + ", ".join(f"{k} {v}" for k, v in counts.items()) + f" -> {out}")


if __name__ == "__main__":
    main()
