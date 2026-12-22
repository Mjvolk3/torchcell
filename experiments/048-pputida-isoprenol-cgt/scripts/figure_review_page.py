# experiments/048-pputida-isoprenol-cgt/scripts/figure_review_page.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.figure_review_page]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/figure_review_page
r"""Build the one-page review PDF of the split figure, with its caption typeset.

The figure-workshop process hands over a REVIEW PAGE, never a bare SVG or PNG:
one page carrying the figure at true print size and the caption set the way the
document will set it, so a caption that no longer matches the panels is visible
rather than assumed. A4 with the note geometry of
``notes/assets/publish/scripts/bib_tex_pdf.sh`` (14 mm side margins, a 182 mm
text block, 10 pt on 12 pt), the caption in ``\\footnotesize`` below the figure.

Reads the exported ``notes/assets/drawio/pputida-isoprenol-task-splits.drawio.pdf``
and writes ``notes/assets/pdf-output/review/pputida-isoprenol-task-splits.pdf``.
Needs Tectonic, which the repo already uses for the manuscript.

    python experiments/048-pputida-isoprenol-cgt/scripts/figure_review_page.py
"""

from __future__ import annotations

import os
import os.path as osp
import shutil
import subprocess
import tempfile

from dotenv import load_dotenv

load_dotenv()

NOTES = osp.dirname(os.environ["ASSET_IMAGES_DIR"])
FIGURE = osp.join(NOTES, "drawio", "pputida-isoprenol-task-splits.drawio.pdf")
OUT_DIR = osp.join(NOTES, "pdf-output", "review")
OUT = osp.join(OUT_DIR, "pputida-isoprenol-task-splits.pdf")

#: The caption is READ FROM THE REPORT, never kept as a second copy here. A
#: review page exists to show a caption that no longer matches its panels; a
#: page carrying its own private copy of the caption cannot do that, because it
#: would keep agreeing with itself while the document drifted.
#: Anchored to THIS file, not to ASSET_IMAGES_DIR: that variable can point at
#: another worktree, which would read a caption from the wrong checkout.
_REPO = osp.abspath(osp.join(osp.dirname(__file__), "..", "..", ".."))
REPORT_TEX = osp.join(
    _REPO, "notes-tex", "metabolism", "048-isoprenol-task", "report-encoder-ladder.tex"
)
FIGURE_LABEL = "fig:splits"


def caption_from_report() -> str:
    r"""The \caption{...} of the figure labelled FIGURE_LABEL, braces matched."""
    with open(REPORT_TEX, encoding="utf-8") as handle:
        tex = handle.read()
    marker = "\\label{" + FIGURE_LABEL + "}"
    if marker not in tex:
        raise SystemExit(f"{FIGURE_LABEL} is not in {REPORT_TEX}")
    head = tex[: tex.index(marker)]
    start = head.rindex("\\caption{")
    i = start + len("\\caption{")
    depth = 1
    while depth:
        if tex[i] == "{":
            depth += 1
        elif tex[i] == "}":
            depth -= 1
            if not depth:
                break
        i += 1
    return tex[start + len("\\caption{") : i]


TEMPLATE = r"""\documentclass[10pt,a4paper]{article}
\usepackage[a4paper,left=14mm,right=14mm,top=18mm,bottom=18mm]{geometry}
\usepackage{graphicx}
\usepackage{helvet}
\usepackage[T1]{fontenc}
\renewcommand{\familydefault}{\sfdefault}
\usepackage[labelformat=empty,justification=justified,singlelinecheck=false]{caption}
\setlength{\parindent}{0pt}
\pagestyle{empty}
\usepackage{capt-of}
\begin{document}
\begin{center}
  \includegraphics[width=179.4mm]{FIGUREPATH}
\end{center}
\captionof{figure}{\footnotesize CAPTIONTEXT}
\end{document}
"""


def main() -> None:
    """Typeset the review page and report where it landed."""
    if not osp.exists(FIGURE):
        raise SystemExit(
            f"{FIGURE} is missing; export the drawio to PDF first, which "
            "figure_task_splits.py's docstring and the campaign note both record"
        )
    os.makedirs(OUT_DIR, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        shutil.copy(FIGURE, osp.join(work, "figure.pdf"))
        source = TEMPLATE.replace("FIGUREPATH", "figure.pdf").replace(
            "CAPTIONTEXT", caption_from_report().strip()
        )
        with open(osp.join(work, "page.tex"), "w", encoding="utf-8") as handle:
            handle.write(source)
        subprocess.run(
            ["tectonic", "-X", "compile", "page.tex", "--outdir", work],
            cwd=work,
            check=True,
            capture_output=True,
        )
        shutil.copy(osp.join(work, "page.pdf"), OUT)
    print(f"review page -> {OUT}")


if __name__ == "__main__":
    main()
