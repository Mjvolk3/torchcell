# experiments/database/scripts/estimated_data_after_onboarding_table.py
# [[experiments.database.scripts.estimated_data_after_onboarding_table]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/estimated_data_after_onboarding_table.py
r"""Typeset the estimated-holdings table as a one-page PDF with its caption.

Reads ``experiments/database/results/estimated_data_after_onboarding.json`` (written by
``estimated_data_after_onboarding.py``), writes a standalone LaTeX file beside it and
builds it with Tectonic. Every number in the table and its caption is read from the
JSON; nothing is typed here.

Run from the repo root, after the estimate script::

    python experiments/database/scripts/estimated_data_after_onboarding_table.py
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Final

REPO: Final = Path(__file__).resolve().parents[3]
RESULTS: Final = REPO / "experiments" / "database" / "results"
ORGANISMS: Final = ("scerevisiae", "ecoli", "pputida")
LABEL: Final = {
    "served_now": "Served now",
    "on_main_not_served": "On main, not yet served",
    "finished_pr_open": "Finished, pull request open",
    "carried_by_pipeline": "Carried by the pipeline",
    "held_by_manual_action": "Held by a manual action",
}


def main() -> int:
    """Write the LaTeX table and build the PDF."""
    d = json.loads((RESULTS / "estimated_data_after_onboarding.json").read_text())
    rows = []
    cum_d = cum_r = 0
    for stage, label in LABEL.items():
        cells = d["table"][stage]
        n_d = sum(cells[o]["n_datasets"] for o in ORGANISMS)
        n_r = sum(cells[o]["n_records"] for o in ORGANISMS)
        missing = sum(cells[o]["n_without_count"] for o in ORGANISMS)
        cum_d += n_d
        cum_r += n_r
        per = " & ".join(
            f"{cells[o]['n_datasets']} & {cells[o]['n_records']:,}" for o in ORGANISMS
        )
        rows.append(
            f"{label} & {per} & {n_d} & {n_r:,} & {missing} & "
            f"\\textbf{{{cum_d}}} & \\textbf{{{cum_r / 1e6:.1f}}} \\\\"
        )
    held = d["table"]["held_by_manual_action"]
    n_dead = len(d["not_loadable_excluded"])
    tex = rf"""\documentclass[10pt]{{article}}
\usepackage[a4paper,landscape,margin=14mm]{{geometry}}
\usepackage{{booktabs,array,helvet,caption}}
\renewcommand{{\familydefault}}{{\sfdefault}}
\captionsetup{{font=footnotesize,labelfont=bf,justification=raggedright,singlelinecheck=false}}
\pagestyle{{empty}}
\begin{{document}}
\begin{{table}}[t]
\caption{{\textbf{{Estimated database holdings after the onboarding work in flight, by
organism.}} Rows are cumulative stages; each organism column pair gives datasets and
experiment records. \emph{{Served now}} is knowledge-graph release {d["release"]}.
\emph{{On main, not yet served}} is every class in the build's dataset map that the
release lacks, so the next rebuild adds it. Record counts in the first three rows are
stored counts. The last two rows use a stored count where a dev store exists and
otherwise the count the source releases, which can exceed what a loader stores; the
\emph{{No count}} column gives the datasets that add nothing to the record total. The
first two rows count dataset classes and the last three count pipeline rows, one per
paper. {n_dead} datasets nothing can load are excluded, as are SPELL and LASER. Of the
{sum(held[o]["n_records"] for o in ORGANISMS):,} records held by a manual action,
most are the released count of one dataset, de Boer 2020.}}
\footnotesize
\setlength{{\tabcolsep}}{{5pt}}
\begin{{tabular}}{{@{{}}l rr rr rr rrr rr@{{}}}}
\toprule
 & \multicolumn{{2}}{{c}}{{\emph{{S. cerevisiae}}}} & \multicolumn{{2}}{{c}}{{\emph{{E. coli}}}}
 & \multicolumn{{2}}{{c}}{{\emph{{P. putida}}}} & \multicolumn{{3}}{{c}}{{This stage}}
 & \multicolumn{{2}}{{c}}{{Cumulative}} \\
\cmidrule(lr){{2-3}}\cmidrule(lr){{4-5}}\cmidrule(lr){{6-7}}\cmidrule(lr){{8-10}}\cmidrule(l){{11-12}}
\textbf{{Stage}} & Datasets & Records & Datasets & Records & Datasets & Records
 & Datasets & Records & No count & Datasets & Records (M) \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
\end{{document}}
"""
    out = RESULTS / "estimated_data_after_onboarding_table.tex"
    out.write_text(tex)
    subprocess.run(["tectonic", "--outdir", str(RESULTS), str(out)], check=True)
    print(RESULTS / "estimated_data_after_onboarding_table.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
