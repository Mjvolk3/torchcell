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

#: The caption, as it will print. Every number in the figure and in this caption
#: comes from the committed artifacts under
#: ``experiments/048-pputida-isoprenol-cgt/results/``; the figure is drawn by
#: ``scripts/figure_task_splits.py`` and this page is built by this script.
CAPTION = r"""
\textbf{Figure 1. The splits of the \emph{P. putida} isoprenol titer task.}
\textbf{a}, The campaign is six rounds of automated design-build-test-learn over an
isoprenol-producing KT2440 chassis, 1,416 released cultures over 401 CRISPRi
constructs. Cycle 0 is a single-guide screen of 121 genes (orange); cycles 1 to 6
combine two to four of those same genes (purple) and introduce no gene the screen
did not already test alone. Cycle 3 re-measures 51 of cycle 2's 54 designs on the
repaired dCas9 vector, so its headline is reproducibility rather than design
generalization. \textbf{b}, One split per forward round: the test part is every
culture of cycle $k$ (red), train and validation are everything measured before it
(blue, yellow), and the later cycles are in no part at all (gray), because they
are data the lab did not have. The ``\texttt{\_temporal}'' variant validates on
cycle $k-1$; the ``\texttt{\_grouped}'' variant and round 1, which has no earlier
cycle, instead hold out a fifth of the designs of each earlier cycle, drawn as a
blue tile over yellow. The refit and test culture counts are printed beside each
row. \textbf{c}, Gene generalization is asked apart from the rounds, for the
reason panel \textbf{a} gives: the cycle-0 screen is split by whole MMseqs2
protein cluster at 30\% sequence identity, or by whole gene at random as the
matched control, and a leave-gene-out fold holds out every combination design
containing one gene together with that gene's own single-guide design. Sizes
shown are seed 0 of the similarity screen and the widest fold, PP\_0815.
\textbf{d}, The protocol every result on this task is reported under. The unit no
split divides is the design within a cycle: all cultures of one construct in one
cycle are in one part. Numbers are read from
\texttt{experiments/048-pputida-isoprenol-cgt/results/}
(\texttt{campaign\_per\_cycle.csv}, \texttt{splits\_summary.csv},
\texttt{clusters/clusters.json}); the figure is drawn by
\texttt{scripts/figure\_task\_splits.py} and this page built by
\texttt{scripts/figure\_review\_page.py}.
"""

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
            "CAPTIONTEXT", CAPTION.strip()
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
