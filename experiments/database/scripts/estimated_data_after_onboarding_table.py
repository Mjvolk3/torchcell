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
#: Two rows: what is served, and what the next rebuild serves once the datasets being
#: onboarded are in. The second row folds the estimate's four later stages.
ROWS: Final = (
    ("Served now", ("served_now",)),
    (
        "After the next rebuild",
        (
            "on_main_not_served",
            "finished_pr_open",
            "carried_by_pipeline",
            "held_by_manual_action",
        ),
    ),
)
#: The palette's yellow fill (``PLOT_PALETTE_FILL``), marking what is gained.
GAIN_FILL: Final = "FFF2CC"


def main() -> int:
    """Write the LaTeX table and build the PDF."""
    d = json.loads((RESULTS / "estimated_data_after_onboarding.json").read_text())
    table = d["table"]
    lines = []
    cum = dict.fromkeys(ORGANISMS, 0)
    cum_r = 0
    for k, (label, stages) in enumerate(ROWS):
        add = {o: sum(table[s][o]["n_datasets"] for s in stages) for o in ORGANISMS}
        add_r = sum(table[s][o]["n_records"] for s in stages for o in ORGANISMS)
        for o in ORGANISMS:
            cum[o] += add[o]
        cum_r += add_r
        per = " & ".join(str(cum[o]) for o in ORGANISMS)
        if k == 0:
            gain = r"\multicolumn{2}{c}{}"
        else:
            gain = (
                rf"\cellcolor{{gain}}\textbf{{+{sum(add.values())}}} & "
                rf"\cellcolor{{gain}}\textbf{{+{add_r / 1e6:.1f}}}"
            )
        lines.append(
            f"{label} & {per} & {sum(cum.values())} & {cum_r / 1e6:.1f} & {gain} "
            + r"\\"
        )
    on_main = table["on_main_not_served"]
    on_main_d = sum(on_main[o]["n_datasets"] for o in ORGANISMS)
    on_main_r = sum(on_main[o]["n_records"] for o in ORGANISMS)
    rest_d = sum(
        table[s][o]["n_datasets"]
        for s in ("finished_pr_open", "carried_by_pipeline", "held_by_manual_action")
        for o in ORGANISMS
    )
    held = table["held_by_manual_action"]
    held_r = sum(held[o]["n_records"] for o in ORGANISMS)
    no_count = sum(table[s][o]["n_without_count"] for s in table for o in ORGANISMS)
    tex = rf"""\documentclass[10pt]{{article}}
\usepackage[a4paper,landscape,margin=14mm]{{geometry}}
\usepackage{{booktabs,array,helvet,caption}}
\usepackage[table]{{xcolor}}
\definecolor{{gain}}{{HTML}}{{{GAIN_FILL}}}
\renewcommand{{\familydefault}}{{\sfdefault}}
\captionsetup{{font=footnotesize,labelfont=bf,justification=raggedright,
  singlelinecheck=false,width=150mm}}
\pagestyle{{empty}}
\begin{{document}}
\begin{{table}}[t]
\centering
\caption{{\textbf{{Estimated database holdings, and what each step gains.}} Datasets
per organism and experiment records in millions, cumulative; the shaded cells are the
gain over the row above. \emph{{Served now}} is knowledge-graph release
{d["release"]}. \emph{{After the next rebuild}} adds every dataset being onboarded:
{on_main_d} already on main ({on_main_r / 1e6:.1f} M stored records) and {rest_d} still
in the pipeline or held by a manual action. For those, the record gain uses the count
the source releases where no store exists, which can exceed what a loader stores, and
{held_r / 1e6:.1f} M of it is held by a manual action, mostly the released count of de
Boer 2020. {no_count} datasets have no count and add nothing to the records. SPELL, LASER and the
{len(d["not_loadable_excluded"])} datasets nothing can load are excluded.}}
\small
\setlength{{\tabcolsep}}{{7pt}}
\renewcommand{{\arraystretch}}{{1.25}}
\begin{{tabular}}{{@{{}}l rrr rr rr@{{}}}}
\toprule
 & \multicolumn{{3}}{{c}}{{Datasets}} & \multicolumn{{2}}{{c}}{{Total}}
 & \multicolumn{{2}}{{c}}{{Gain}} \\
\cmidrule(lr){{2-4}}\cmidrule(lr){{5-6}}\cmidrule(l){{7-8}}
 & \emph{{S. cerevisiae}} & \emph{{E. coli}} & \emph{{P. putida}}
 & Datasets & Records (M) & Datasets & Records (M) \\
\midrule
{chr(10).join(lines)}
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
