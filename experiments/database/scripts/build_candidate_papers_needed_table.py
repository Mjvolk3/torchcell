# experiments/database/scripts/build_candidate_papers_needed_table
# [[experiments.database.scripts.build_candidate_papers_needed_table]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/build_candidate_papers_needed_table
"""Which ranked yeast candidates still lack a primary paper in Zotero.

Every row of the ranking in ``build_candidate_datasets_table.py`` is checked two ways.
A row whose DOI appears in a loader under ``torchcell/datasets/scerevisiae`` is served
and leaves the list. For the rest, the paper is looked up by DOI in the zotero-desk
cache of both libraries: the group library's ``database`` collection tree is where a
dataset's primary paper is filed, so a paper counts as held only when an item there
carries a PDF. A copy anywhere else is reported, because it only needs filing.

Writes
  - notes-tex/database/database-expansion-200/tables/papers_needed.tex
  - experiments/database/results/candidates/candidate_papers_needed.csv

``candidate_paper_dois.json`` beside this script is the one hand-kept input: the DOI
of each row whose link is a PubMed or PMC page, with how it was resolved.
"""

import csv
import json
import os.path as osp
import re
from datetime import date
from typing import Literal

from build_candidate_datasets_table import (
    REPO,
    RESULTS,
    TEX_DIR,
    link_tex,
    ranked,
    tex_escape,
)
from pydantic import BaseModel

HERE = osp.dirname(osp.abspath(__file__))
DOIS = osp.join(HERE, "candidate_paper_dois.json")
CACHE_DIR = osp.expanduser("~/.local/share/zotero-desk")
GROUP = osp.join(CACHE_DIR, "library-group-6582362.json")
PERSONAL = osp.join(CACHE_DIR, "library-user-9025336.json")
DATABASE_COLLECTION = "WTDHGDPE"
LOADERS = "torchcell/datasets/scerevisiae"
CSV_OUT = RESULTS / "candidates" / "candidate_papers_needed.csv"
DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"<>]+")

Held = Literal[
    "absent", "personal library", "group library", "database, no PDF", "no DOI"
]
HELD_TEX = {
    "absent": "not in Zotero",
    "personal library": "personal library, file a copy",
    "group library": "group library, move into \\texttt{database}",
    "database, no PDF": "in \\texttt{database}, attach the PDF",
    "no DOI": "no DOI, not checked",
}


class PaperNeeded(BaseModel):
    """One ranked row whose primary paper is not filed in ``database`` with a PDF."""

    rank: int
    name: str
    citation: str
    paper_url: str
    doi: str
    klass: str
    measurements: int
    held: Held
    zotero_key: str


def norm(doi: str) -> str:
    return doi.lower().rstrip(".,;)")


def library(path: str) -> tuple[dict[str, dict[str, object]], set[str]]:
    """Live top-level items by key, and the keys that carry a PDF."""
    items = json.load(open(path))["items"]
    pdfs = {
        v["parentItem"]
        for v in items.values()
        if v["itemType"] == "attachment"
        and v.get("contentType") == "application/pdf"
        and v.get("parentItem")
    }
    top = {
        k: v
        for k, v in items.items()
        if not v.get("parentItem")
        and not v.get("deleted")
        and v["itemType"] not in ("attachment", "note", "annotation")
    }
    return top, pdfs


def by_doi(items: list[dict[str, object]]) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    for v in items:
        for field in ("DOI", "url", "extra"):
            for m in DOI_RE.findall(str(v.get(field) or "")):
                out.setdefault(norm(m), v)
    return out


def served_dois(loaders: tuple[str, ...] = (LOADERS,)) -> set[str]:
    """Every DOI named in a loader of this checkout under the given directories."""
    found: set[str] = set()
    for loader_dir in loaders:
        for path in sorted((REPO / loader_dir).glob("*.py")):
            found |= {norm(d) for d in DOI_RE.findall(path.read_text())}
    return found


Items = dict[str, dict[str, object]]


class Holdings(BaseModel):
    """Where Zotero holds each DOI, from the zotero-desk cache of both libraries.

    ``db_pdf`` is the filing a dataset's primary paper needs: an item in the group
    library's ``database`` collection tree that carries a PDF.
    """

    db_pdf: Items
    db_any: Items
    group_any: Items
    personal_any: Items


def holdings() -> Holdings:
    """Read both library caches once and index their items by DOI."""
    group, group_pdf = library(GROUP)
    personal, personal_pdf = library(PERSONAL)
    collections = json.load(open(GROUP))["collections"]
    tree = {DATABASE_COLLECTION} | {
        k
        for k, v in collections.items()
        if v.get("parentCollection") == DATABASE_COLLECTION
    }
    in_db = [v for v in group.values() if tree & set(v["collections"])]  # type: ignore[call-overload]
    return Holdings(
        db_pdf=by_doi([v for v in in_db if v["key"] in group_pdf]),
        db_any=by_doi(in_db),
        group_any=by_doi([v for v in group.values() if v["key"] in group_pdf]),
        personal_any=by_doi([v for v in personal.values() if v["key"] in personal_pdf]),
    )


def held_where(doi: str, held_in: Holdings) -> tuple[Held, dict[str, object] | None]:
    """Where a paper that is not filed in ``database`` with a PDF sits, and its item."""
    if not doi:
        return "no DOI", None
    if doi in held_in.db_any:
        return "database, no PDF", held_in.db_any[doi]
    if doi in held_in.group_any:
        return "group library", held_in.group_any[doi]
    if doi in held_in.personal_any:
        return "personal library", held_in.personal_any[doi]
    return "absent", None


def audit() -> tuple[list[PaperNeeded], int, int]:
    rows, _ = ranked()
    fixed = json.load(open(DOIS))
    served = served_dois()
    held_in = holdings()

    out: list[PaperNeeded] = []
    n_served = n_held = 0
    for rank, c in enumerate(rows, start=1):
        if "doi.org/" in c.url:
            doi = norm(c.url.split("doi.org/", 1)[1])
        else:
            doi = norm(fixed[c.url]["doi"])
        if doi and doi in served:
            n_served += 1
            continue
        if doi and doi in held_in.db_pdf:
            n_held += 1
            continue
        held, hit = held_where(doi, held_in)
        out.append(
            PaperNeeded(
                rank=rank,
                name=c.name,
                citation=c.citation,
                paper_url=f"https://doi.org/{doi}" if doi else c.url,
                doi=doi,
                klass=c.klass,
                measurements=(c.instances_n or 0) * (c.dim or 1),
                held=held,
                zotero_key=str(hit["key"]) if hit else "",
            )
        )
    return out, n_served, n_held


def render(rows: list[PaperNeeded], n_served: int, n_held: int, today: str) -> str:
    hdr = (
        r"\textbf{\#} & \textbf{Dataset and citation} & \textbf{Paper} & "
        r"\textbf{Class} & \textbf{Meas.} & \textbf{Zotero} \\"
    )
    absent = sum(r.held == "absent" for r in rows)
    head = (
        r"""\begin{landscape}
\begingroup
\footnotesize
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.15}
\begin{longtable}{@{}r@{\hspace{4pt}} L{92mm} L{58mm} L{34mm} r L{44mm}@{}}
\caption[]{Papers to file, as of """
        + today
        + r""". Each row is a ranked candidate that no \org{S. cerevisiae}
loader cites and whose primary paper has no PDF in the group library's \texttt{database}
collection; \emph{\#} is the rank in Table~\ref{tab:candidates}. Of the """
        + str(len(rows) + n_served + n_held)
        + r""" ranked rows, """
        + str(n_served)
        + r""" are served and """
        + str(n_held)
        + r""" have their paper filed with a PDF, which leaves """
        + str(len(rows))
        + r""", of which """
        + str(absent)
        + r""" are in neither Zotero library. \emph{Meas.} is instances times readout
dimension as ranked. \emph{Zotero} says where a copy already exists, with its item key;
papers are matched by DOI, so an item filed without one is not seen. Every link is
clickable.}
\label{tab:papers-needed}\\
\toprule
"""
        + hdr
        + r"""
\midrule
\endfirsthead
\multicolumn{6}{@{}l}{\footnotesize\emph{Table~\ref{tab:papers-needed}, continued}}\\
\toprule
"""
        + hdr
        + r"""
\midrule
\endhead
\bottomrule
\endfoot
"""
    )
    lines = []
    for r in rows:
        cite = r"\textbf{" + tex_escape(r.name) + r"}\newline " + tex_escape(r.citation)
        where = HELD_TEX[r.held] + (
            r" (\texttt{" + r.zotero_key + "})" if r.zotero_key else ""
        )
        lines.append(
            " & ".join(
                [
                    str(r.rank),
                    cite,
                    link_tex(r.paper_url),
                    tex_escape(r.klass),
                    f"{r.measurements:,}",
                    where,
                ]
            )
            + r" \\"
        )
        lines.append(r"\addlinespace[4pt]")
    return (
        head + "\n".join(lines) + "\n\\end{longtable}\n\\endgroup\n\\end{landscape}\n"
    )


def main() -> None:
    rows, n_served, n_held = audit()
    today = date.today().isoformat()
    tex = TEX_DIR / "papers_needed.tex"
    tex.write_text(
        "%% GENERATED FILE -- do not hand-edit.\n"
        "%% SOURCE: experiments/database/scripts/"
        "build_candidate_papers_needed_table.py\n"
        + render(rows, n_served, n_held, today)
    )
    print(f"Wrote {tex.relative_to(REPO)}")
    with open(CSV_OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(PaperNeeded.model_fields))
        w.writeheader()
        w.writerows(r.model_dump() for r in rows)
    print(f"Wrote {CSV_OUT.relative_to(REPO)}")
    counts: dict[str, int] = {}
    for r in rows:
        counts[r.held] = counts.get(r.held, 0) + 1
    print(
        f"{len(rows) + n_served + n_held} ranked; {n_served} served; "
        f"{n_held} filed with a PDF; {len(rows)} to file: {counts}"
    )


if __name__ == "__main__":
    main()
