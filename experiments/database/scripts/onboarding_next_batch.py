# experiments/database/scripts/onboarding_next_batch.py
# [[experiments.database.scripts.onboarding_next_batch]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/onboarding_next_batch.py
"""Write the next onboarding batch: the highest-ranked yeast rows ready to run.

A row is ready when its primary paper is filed in the Zotero ``database``
collection with a PDF, no yeast loader names its DOI, and no earlier batch file
(``onboarding_yeast_batch_*.json`` beside this script) holds it. Rows keep the
ranking's order.

    python experiments/database/scripts/onboarding_next_batch.py --name 03 --size 25
"""

import argparse
import json
from pathlib import Path

from build_candidate_papers_needed_table import (
    DATABASE_COLLECTION,
    DOIS,
    GROUP,
    by_doi,
    library,
    norm,
    ranked,
    served_dois,
)

from torchcell.onboarding.state import slugify

HERE = Path(__file__).parent


def free_slug(slug: str, taken: set[str]) -> str:
    """``slug``, or ``slug`` with the first free letter suffix, and mark it taken.

    Two rows by the same first author in the same year would share a slug, and with
    it a branch and a state directory (Sousa 2013 has two screens in the table).
    """
    choice = next(s for s in (slug, *(slug + ch for ch in "bcdefgh")) if s not in taken)
    taken.add(choice)
    return choice


def ready_rows() -> list[dict[str, str]]:
    """Ranked rows with a filed PDF, no loader and no earlier batch, in rank order."""
    rows, _ = ranked()
    fixed = json.loads(Path(DOIS).read_text())
    served = served_dois()
    group, group_pdf = library(GROUP)
    collections = json.loads(Path(GROUP).read_text())["collections"]
    tree = {DATABASE_COLLECTION} | {
        k
        for k, v in collections.items()
        if v.get("parentCollection") == DATABASE_COLLECTION
    }
    filed = by_doi(
        [
            v
            for v in group.values()
            if tree & set(v["collections"]) and v["key"] in group_pdf  # type: ignore[call-overload]
        ]
    )
    earlier = [
        r
        for path in HERE.glob("onboarding_yeast_batch_*.json")
        for r in json.loads(path.read_text())
    ]
    batched = {norm(r["doi"]) for r in earlier}
    # The table's DOI for a row can differ from the one an earlier batch ran it
    # under (Teyssonniere 2024 was drawn twice that way), so the row name counts too.
    # The name, not the slug: two papers can share first author and year.
    batched_names = {r["row_name"] for r in earlier}
    taken = {r.get("slug") or slugify(r["row_name"]) for r in earlier}
    out = []
    for rank, c in enumerate(rows, start=1):
        url = c.url
        doi = norm(
            url.split("doi.org/", 1)[1] if "doi.org/" in url else fixed[url]["doi"]
        )
        if c.name in batched_names:
            continue
        if doi and doi in filed and doi not in served and doi not in batched:
            out.append(
                {
                    "row_name": c.name,
                    "doi": doi,
                    "slug": free_slug(slugify(c.name), taken),
                    "rank": str(rank),
                    "klass": c.klass,
                }
            )
    return out


def main() -> None:
    """Write the batch file and print its rows."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="batch label, for example 03")
    parser.add_argument("--size", type=int, default=25)
    args = parser.parse_args()
    ready = ready_rows()
    batch = ready[: args.size]
    slugs = [r["slug"] for r in batch]
    assert len(set(slugs)) == len(slugs), "two rows share a slug"
    out = HERE / f"onboarding_yeast_batch_{args.name}.json"
    out.write_text(
        json.dumps(
            [{k: r[k] for k in ("row_name", "doi", "slug")} for r in batch], indent=1
        )
        + "\n"
    )
    for r in batch:
        print(f"{r['rank']:>4}  {r['slug']:<24} {r['klass']:<28} {r['row_name']}")
    print(f"{len(batch)} of {len(ready)} ready rows -> {out}")


if __name__ == "__main__":
    main()
