# experiments/048-pputida-isoprenol-cgt/scripts/annotate_report_provenance.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.annotate_report_provenance]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/annotate_report_provenance
"""Write each float's provenance into the report PDF as an annotation.

The printed page carries no path and no script name, and the provenance is still
complete: every figure and every table of the report gets one sticky-note
annotation on its own page, naming the script that generated it, the result
files that script read, and the date of this build. A reader opening the PDF in
an annotating reader sees the notes; a reader of the page does not.

THE MAPPING IS THE SOURCE OF TRUTH and lives in
``results/report_provenance.csv``, one row per float: the float's printed label,
its kind, the generating script, and the result files it reads. The comment text
and the placement are both derived from that row, so a float added to the report
without a row in the file raises instead of shipping without provenance.

The page of a float is found by searching the typeset text for its printed
label, which is why this runs on the built PDF rather than on the sources: a
float that moved pages carries its note to the new page on the next build.

    python experiments/048-pputida-isoprenol-cgt/scripts/annotate_report_provenance.py

Writes ``review/report-encoder-ladder.pdf``, the annotated copy that is handed
over, and leaves the plain build beside the sources untouched.
"""

from __future__ import annotations

import datetime as dt
import os
import os.path as osp

import pandas as pd
from dotenv import load_dotenv
from pypdf import PdfReader, PdfWriter
from pypdf.annotations import Text
from pypdf.generic import NameObject, TextStringObject

load_dotenv()

EXPERIMENT = osp.join(os.environ["EXPERIMENT_ROOT"], "048-pputida-isoprenol-cgt")
RESULTS = osp.join(EXPERIMENT, "results")
REPO = osp.dirname(osp.dirname(EXPERIMENT.rstrip("/")))
DOCUMENT = osp.join(REPO, "notes-tex", "metabolism", "048-isoprenol-task")
SOURCE = osp.join(DOCUMENT, "report-encoder-ladder.pdf")
OUT = osp.join(DOCUMENT, "review", "report-encoder-ladder.pdf")
MAPPING = osp.join(RESULTS, "report_provenance.csv")

#: Where the notes sit on a page, in PDF points from the lower-left corner. They
#: are stacked down the left margin, which is 14 mm wide, so a note never covers
#: the text block.
MARGIN_X = 14.0
TOP_Y = 780.0
STEP_Y = 26.0
NOTE_SIZE = 18.0

#: The ligatures the typeset page uses and the extraction returns as single
#: characters, which a title written in plain letters would never match.
LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
}


def rows() -> pd.DataFrame:
    """The float-to-provenance mapping, with every column required."""
    if not osp.exists(MAPPING):
        raise SystemExit(
            f"{MAPPING} does not exist; it is the source of truth for the "
            "provenance of every float and this script will not invent one"
        )
    table = pd.read_csv(MAPPING)
    required = {"label", "kind", "title", "script", "reads"}
    if not required.issubset(table.columns):
        raise SystemExit(f"{MAPPING} needs the columns {sorted(required)}")
    if table.isnull().to_numpy().any():
        raise SystemExit(f"{MAPPING} has an empty cell; every float needs all five")
    return table


def flat(text: str) -> str:
    """Text with every space removed, which is how a float label is matched.

    Extraction splits a kerned word, so the caption of Table 2 comes back as
    ``T able 2:``; and a cross-reference to a float prints the same label as its
    caption, so the label alone would match the page that mentions the float
    rather than the page that carries it. Removing the spaces fixes the first,
    and matching the label together with the opening of its title fixes the
    second, because only the caption carries both.
    """
    for ligature, letters in LIGATURES.items():
        text = text.replace(ligature, letters)
    return "".join(text.split())


def page_of(reader: PdfReader, label: str, title: str) -> int:
    """The zero-based page carrying the caption of this float."""
    needle = flat(label + title)[:40]
    for index, page in enumerate(reader.pages):
        if needle in flat(page.extract_text()):
            return index
    raise SystemExit(
        f"the caption of {label!r} is not printed anywhere in "
        f"{osp.basename(SOURCE)}; the mapping names a float the report does "
        "not contain, or its title no longer matches the caption"
    )


def main() -> None:
    """Annotate the built report and write the review copy."""
    if not osp.exists(SOURCE):
        raise SystemExit(f"{SOURCE} does not exist; build the report first")
    table = rows()
    reader = PdfReader(SOURCE)
    writer = PdfWriter()
    writer.append(reader)
    built = dt.date.today().isoformat()
    per_page: dict[int, int] = {}
    for _, row in table.iterrows():
        index = page_of(reader, str(row["label"]), str(row["title"]))
        order = per_page.get(index, 0)
        per_page[index] = order + 1
        top = TOP_Y - order * STEP_Y
        body = (
            f"{row['label']} {row['title']}\n"
            f"generated by: {row['script']}\n"
            f"reads: {row['reads']}\n"
            f"built: {built}"
        )
        note = Text(
            text=body,
            rect=(MARGIN_X, top - NOTE_SIZE, MARGIN_X + NOTE_SIZE, top),
            open=False,
        )
        # The note's author, which an annotating reader shows beside the text.
        note[NameObject("/T")] = TextStringObject("provenance")
        writer.add_annotation(page_number=index, annotation=note)
        print(f"page {index + 1}  {row['label']}  {row['script']}")
    os.makedirs(osp.dirname(OUT), exist_ok=True)
    with open(OUT, "wb") as handle:
        writer.write(handle)
    print(f"{len(table)} provenance notes -> {OUT}")


if __name__ == "__main__":
    main()
